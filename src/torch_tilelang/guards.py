"""Bind dynamic access constraints to value slots in a graph execution plan."""

from __future__ import annotations

from contextlib import ExitStack
from typing import NamedTuple

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _pop_mode, _pop_mode_temporarily, _push_mode
from tvm import relax

from .errors import UnsupportedGraphError
from .fx_embedding_bag import ATEN_BAGS
from .layout import RESHAPE_VIEW_SYMBOL, storage_op
from .ops.embedding_bag import match_embedding_bag, match_grouped_bags
from .ops.indexing import index_bounds

_INPUT_GUARDS = "torch_tilelang.input_guards"


class IndexGuard(NamedTuple):
    slot: int
    extent: int
    kind: str
    axis: int = 0

    def check(self, lo, hi):
        if self.kind == "offsets":
            if lo != 0 or hi > self.extent:
                raise RuntimeError(f"embedding_bag offsets must start at 0 and not exceed {self.extent}")
            return
        if self.kind == "rows":
            if lo < 0 or hi >= self.extent:
                raise RuntimeError(f"embedding_bag index {lo if lo < 0 else hi} outside [0, {self.extent})")
            return
        if lo < -self.extent or hi >= self.extent:
            bad = lo if lo < -self.extent else hi
            raise IndexError(f"index {bad} is out of bounds for dimension {self.axis} with size {self.extent}")


def check_guards(guards, values):
    # A shared vector can have several consumers with different bounds.
    # Reuse the host reduction only within this invocation, in program order.
    ranges = {}
    for guard in guards:
        ordered = guard.kind == "offsets"
        key = (guard.slot, ordered)
        if key not in ranges:
            # A host index may override cpu or reshape on the instance.
            # Inspect its storage without invoking user methods.
            vector = torch.flatten(torch.Tensor.cpu(values[guard.slot]))
            if ordered:
                if torch.any(vector[1:] < vector[:-1]):
                    raise RuntimeError("embedding_bag offsets must be nondecreasing")
                bounds = vector[0], vector[-1]
            else:
                bounds = torch.aminmax(vector)
            ranges[key] = tuple(map(int, bounds))
        guard.check(*ranges[key])


def _kernel_guards(func):
    """Use the same verified ABI and computation as the schedules."""
    if bounds := index_bounds(func):
        return tuple(IndexGuard(b.operand, b.extent, "paired", b.axis) for b in bounds)
    buffers = match_embedding_bag(func) or match_grouped_bags(func)
    if not buffers:
        return ()
    guards = []
    for i in range(0, 3 * (len(buffers) // 4), 3):
        indices, _, table = buffers[i:i + 3]
        guards.append(IndexGuard(i, int(table.shape[0]), "rows"))
        guards.append(IndexGuard(i + 1, int(indices.shape[0]), "offsets"))
    return tuple(guards)


def _input_accesses(mod):
    """Trace bounds to inputs through views that preserve flattened index order."""
    main = mod["main"]
    slots = {param: i for i, param in enumerate(main.params)}
    for binding in (b for block in main.body.blocks for b in block.bindings):
        expr = binding.value
        if storage_op(expr) == RESHAPE_VIEW_SYMBOL:
            slots[binding.var] = slots.get(expr.args[1])
        elif isinstance(expr, relax.Call) and getattr(expr.op, "name", None) == "relax.call_tir":
            for bound in _kernel_guards(mod[expr.args[0]]):
                slot = slots.get(expr.args[1].fields[bound.slot])
                yield binding.var, bound._replace(slot=slot) if slot is not None else None


def _retained_guards(main):
    if main.attrs is not None and _INPUT_GUARDS in main.attrs:
        for slot, extent, kind, axis in main.attrs[_INPUT_GUARDS]:
            guard = IndexGuard(int(slot), int(extent), str(kind), int(axis))
            if not 0 <= guard.slot < len(main.params) or guard.extent <= 0 or guard.kind not in ("paired", "rows", "offsets"):
                raise UnsupportedGraphError("Invalid dynamic index guard metadata")
            yield guard


def _native_input_guards(mod):
    """Resolve every access, including eliminated ones, before running native Torch."""
    checks = list(_retained_guards(mod["main"]))
    for _, guard in _input_accesses(mod):
        if guard is None:
            # Integer arithmetic stays in Torch before the partition boundary.
            raise UnsupportedGraphError("Native dispatch requires input-backed indices")
        checks.append(guard)
    return checks


def check_native_guards(mod, args):
    """Check an imported FX partition without compiling or launching its kernels."""
    check_guards(_native_input_guards(mod), args)


def snapshot_replay_inputs(mod, args):
    """Keep checked indices private to both runners for the duration of profiling."""
    checks = _native_input_guards(mod)
    inputs = list(args)
    for slot in {guard.slot for guard in checks}:
        inputs[slot] = args[slot].clone()
    # Check each copy against every use. A shared index may have different
    # bounds at each use, even through a reshape.
    check_guards(checks, inputs)
    return tuple(inputs)


class _NativeAccessChecks(TorchDispatchMode):
    """Check concrete indices after user transformations, before the Torch kernel."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        # Never inspect a wrapper's storage. Its own dispatch owns the access.
        if not types:
            with torch._C.DisableTorchFunction():
                if func is torch.ops.aten.index.Tensor:
                    table, indices = args
                    if table.ndim == len(indices) == 3 and indices[0] is None and all(
                        isinstance(v, torch.Tensor) and v.dtype in (torch.int32, torch.int64) and v.ndim == 1 and v.numel()
                        for v in indices[1:]
                    ):
                        check_guards((IndexGuard(i, table.shape[i], "paired", i) for i in (1, 2)), indices)
                elif func in ATEN_BAGS:
                    table, rows, offsets = args[:3]
                    if rows.numel() and offsets.numel():
                        check_guards((IndexGuard(1, table.shape[0], "rows"), IndexGuard(2, rows.numel(), "offsets")), args)
        return func(*args, **(kwargs or {}))


def guard_native_accesses(reference):
    def run(*args):
        # Place checks below user modes without calling their enter/exit hooks.
        with ExitStack() as stack:
            modes = [stack.enter_context(_pop_mode_temporarily()) for _ in range(torch._C._len_torch_dispatch_stack())]
            stack.enter_context(_NativeAccessChecks())
            for mode in reversed(modes):
                _push_mode(mode)
                stack.callback(_pop_mode)
            return reference(*args)
    return run


def eliminate_dead_code(mod):
    """Retain observable index errors when Relax drops a value-only computation."""
    before = relax.analysis.get_var2val(mod["main"])
    result = relax.transform.DeadCodeElimination()(mod)
    after = relax.analysis.get_var2val(result["main"])
    if len(before) == len(after):
        return result

    checks = []
    removed = False
    # Include surviving input checks in binding order so that a later dead
    # operation cannot mask an earlier live operation's error (or vice versa).
    for value, guard in _input_accesses(mod):
        if value not in after:
            removed = True
            if guard is None:
                raise UnsupportedGraphError("Cannot preserve an eliminated index check for a computed operand")
        if guard is not None:
            checks.append(tuple(guard))
    if removed:
        result["main"] = result["main"].with_attr(_INPUT_GUARDS, checks)
    return result


class GuardPlan:
    """Hoist input checks, leaving intermediate checks with their consumers."""

    def __init__(self, functions, main):
        self._bounds = {name: _kernel_guards(func) for name, func in functions.items()}
        self._num_inputs = len(main.params)
        self._inputs = {}
        for guard in _retained_guards(main):
            self._add_input(guard)

    def _add_input(self, guard):
        self._inputs.setdefault((guard.slot, guard.kind, guard.extent), guard)

    def bind(self, name, inputs) -> tuple[IndexGuard, ...]:
        # One PrimFunc may serve multiple calls with different operands.
        local = []
        for bound in self._bounds[name]:
            guard = bound._replace(slot=inputs[bound.slot])
            if guard.slot < self._num_inputs:
                self._add_input(guard)
            else:
                local.append(guard)
        return tuple(local)

    @property
    def input_guards(self):
        return tuple(self._inputs.values())

    @property
    def has_guards(self):
        return bool(self._inputs) or any(self._bounds.values())
