"""Bind dynamic access constraints to value slots in a graph execution plan."""

from __future__ import annotations

from typing import NamedTuple

import torch
from tvm import relax

from .errors import UnsupportedGraphError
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
            vector = values[guard.slot].cpu().reshape(-1)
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


def eliminate_dead_code(mod):
    """Retain observable index errors when Relax drops a value-only computation."""
    before = relax.analysis.get_var2val(mod["main"])
    result = relax.transform.DeadCodeElimination()(mod)
    after = relax.analysis.get_var2val(result["main"])
    if len(before) == len(after):
        return result

    slots = {param: i for i, param in enumerate(mod["main"].params)}
    checks = []
    removed = False
    # Include surviving input checks in binding order so that a later dead
    # operation cannot mask an earlier live operation's error (or vice versa).
    for binding in (b for block in mod["main"].body.blocks for b in block.bindings):
        expr = binding.value
        if not isinstance(expr, relax.Call) or getattr(expr.op, "name", None) != "relax.call_tir":
            continue
        for guard in _kernel_guards(mod[expr.args[0]]):
            source = expr.args[1].fields[guard.slot]
            if binding.var not in after:
                removed = True
                while storage_op(before.get(source)) == RESHAPE_VIEW_SYMBOL:
                    source = before[source].args[1]
                if source not in slots:
                    raise UnsupportedGraphError("Cannot preserve an eliminated index check for a computed operand")
            if source in slots:
                checks.append(tuple(guard._replace(slot=slots[source])))
    if removed:
        result["main"] = result["main"].with_attr(_INPUT_GUARDS, checks)
    return result


class GuardPlan:
    """Hoist input checks, leaving intermediate checks with their consumers."""

    def __init__(self, functions, main):
        self._bounds = {name: _kernel_guards(func) for name, func in functions.items()}
        self._num_inputs = len(main.params)
        self._inputs = {}
        if main.attrs is not None and _INPUT_GUARDS in main.attrs:
            for slot, extent, kind, axis in main.attrs[_INPUT_GUARDS]:
                guard = IndexGuard(int(slot), int(extent), str(kind), int(axis))
                if not 0 <= guard.slot < self._num_inputs or guard.extent <= 0 or guard.kind not in ("paired", "rows", "offsets"):
                    raise UnsupportedGraphError("Invalid dynamic index guard metadata")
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
