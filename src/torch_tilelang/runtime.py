"""Bind immutable value graphs to executable calls with per-invocation storage."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from threading import Lock

import torch
from tilelang import tvm
from tvm import tirx

from . import device
from .compat.tilelang import compile_kernel, describe_kernel, resolve_graph_context
from .config import GraphConfig
from .errors import UnsupportedGraphError, UnsupportedScheduleError
from .guards import alignment, check_precision, validate_inputs
from .ir import Graph, Group, leaves, transform
from .planning import MATRIX, REDUCE

_workers = ThreadPoolExecutor(max_workers=6, thread_name_prefix="tilelang")


@dataclass(frozen=True)
class _TensorSpec:
    shape: tuple[int, ...]
    dtype: torch.dtype

    @classmethod
    def of(cls, ref):
        return cls(ref.spec.shape, ref.spec.torch_dtype)


_REDUCTIONS = REDUCE | MATRIX | {"bag", "indexed_dot", "normalize"}


def _reduces(group, fn):
    if group.root.op not in {"relax", "kernel"}:
        return any(v.op in _REDUCTIONS for v in group.nodes)
    # Legalization may turn a single reduction into several tensor operations.
    # A reduction block initializes its accumulator before consuming elements.
    found = False

    def visit(node):
        nonlocal found
        if isinstance(node, tirx.SBlock) and node.init is not None:
            found = True

    tirx.stmt_functor.post_order_visit(fn.body, visit)
    return found


@dataclass(frozen=True)
class Program:
    graph: Graph
    groups: tuple[Group, ...]
    functions: tuple
    constants: tuple = ()
    matrix_types: frozenset = frozenset()
    autocast_sensitive: bool = False
    calls: tuple = ()

    @cached_property
    def output_reductions(self):
        reduced = set()
        for group, fn in zip(self.groups, self.functions, strict=True):
            if reduced.intersection(group.inputs) or _reduces(group, fn):
                reduced.update(group.outputs)
        return tuple(v in reduced for v in leaves(self.graph.outputs))

    @cached_property
    def reshape_inputs(self):
        reshaped = {g.inputs[0] for g in self.groups if g.root.op == "view" and g.root.spec.transpose == g.inputs[0].spec.transpose}
        return tuple(i for i, v in enumerate(self.graph.inputs) if v in reshaped)

    @cached_property
    def retire(self):
        """Precompute the last read, including reads by the return expression."""
        last = {}
        for i, group in enumerate(self.groups):
            for ref in group.inputs + group.outputs:
                last[ref] = i
        for x in leaves(self.graph.outputs):
            last.pop(x, None)
        drops = [[] for _ in self.groups]
        for value, i in last.items():
            drops[i].append(value)
        return tuple(tuple(row) for row in drops)


class KernelPool:
    """Share lowered code and in-flight compilation within a compilation scope."""

    def __init__(self):
        self._lock = Lock()
        self._functions = {}
        self._jobs = {}

    def lower(self, graph, groups, schedule):
        functions = []
        types = set()
        for group in groups:
            if group.root.op in {"view", "relax"}:
                functions.append(None)
                continue
            types.update(v.spec.dtype for v in group.nodes if v.op in MATRIX or v.op == "indexed_dot")
            key = device.signature(group), schedule
            with self._lock:
                if key not in self._functions:
                    self._functions[key] = device.emit(group, schedule)
                functions.append(self._functions[key])
        sensitive = any(v.autocast_sensitive for g in groups for v in g.nodes)
        return Program(graph, groups, tuple(functions), matrix_types=frozenset(types), autocast_sensitive=sensitive)

    def link(self, program, config, compiler=None):
        pending = {}
        for fn in program.functions:
            if fn is None or fn in pending:
                continue
            if compiler:
                pending[fn] = compiler(fn, config)
                continue
            key = fn, config.target
            with self._lock:
                if key not in self._jobs:
                    self._jobs[key] = _workers.submit(compile_kernel, fn, config)
                pending[fn] = self._jobs[key]
        return pending if compiler else {k: future.result() for k, future in pending.items()}


def register_inputs(inputs, device):
    if device.type == "npu":
        stream = torch.npu.current_stream(device)
        for tensor in dict.fromkeys(inputs):
            if tensor.device == device:
                tensor.record_stream(stream)


class TorchGraphRunner:
    def __init__(self, program, config, pool, compiler=None, mod=None):
        self.program = program
        self.config = config
        self._compiler = compiler
        self.mod = mod
        self.main = mod["main"] if mod is not None else None
        self.backend_context = resolve_graph_context(config) if compiler is None else None
        self.target_backend = self.backend_context.module.name if self.backend_context else None
        self.execution_backend = self.backend_context.execution_backend.name if self.backend_context else None
        self.constants = dict(program.constants)
        if self.constants:
            # Rebinding kernels preserves the same snapshots and their device copies.
            self._constant_lock = Lock()
            self._device_constants = {}
            self._returned_constants = set()
            for ref in leaves(program.graph.outputs):
                while ref.op == "view":
                    ref = ref.args[0]
                if ref in self.constants:
                    self._returned_constants.add(ref)
        self._bind(pool.link(program, config, compiler))

    def _bind(self, bound):
        program = self.program
        self.kernels = {str(fn.attrs["global_symbol"]): k for fn, k in bound.items()}
        if self.backend_context and any(k.backend.name != self.target_backend for k in self.kernels.values()):
            raise RuntimeError("kernel backend does not match the requested target")
        self._steps = tuple(zip(program.groups, (bound.get(fn) for fn in program.functions), program.retire, strict=True))
        self.kernel_count = sum(fn is not None for fn in program.functions)
        self.kernel_reports = tuple(describe_kernel(k) for _, k, _ in self._steps if hasattr(k, "prim_func"))
        self.input_specs = tuple(map(_TensorSpec.of, program.graph.inputs))
        attrs = self.main.attrs if self.main is not None else {}
        self.input_alignments = tuple(map(int, (attrs or {}).get("tl.offset_alignment", (0,) * len(self.input_specs))))
        self.output_specs = {call: tuple(map(_TensorSpec.of, outputs)) for call, outputs in program.calls}
        self.output_reductions = program.output_reductions
        self.reshape_inputs = program.reshape_inputs
        self.has_reduction = any(n.op in REDUCE for g in program.groups for n in g.nodes)
        self.requires_fp32_matmul = "float32" in program.matrix_types
        self.has_transposed_inputs = any(v.spec.transpose for v in program.graph.inputs)
        self.has_transpose_views = any(g.root.op == "view" and g.root.spec.transpose for g in program.groups)

    def launches(self):
        """Expose scheduled calls in execution order, without allocation details."""
        for group, kernel, _ in self._steps:
            if kernel is not None:
                yield group, kernel

    def check_context(self, args, device=None) -> torch.device:
        inputs = args
        if len(inputs) != len(self.input_specs):
            raise ValueError(f"Expected {len(self.input_specs)} tensors, got {len(inputs)}")
        actual = validate_inputs(inputs, require_npu=self._compiler is None)
        if device is not None and actual != device:
            raise UnsupportedGraphError(f"Expected inputs on {device}, got {actual}")
        device = actual
        self.check_precision(device)
        for tensor, ref in zip(inputs, self.program.graph.inputs):
            spec = ref.spec
            if tensor.shape != spec.shape or tensor.dtype != spec.torch_dtype:
                raise ValueError(f"Expected compiled shape {spec.shape} and dtype {spec.dtype}")
            contiguous = tensor.t().is_contiguous() if spec.transpose else tensor.is_contiguous()
            if not contiguous or alignment(tensor) < spec.alignment:
                raise UnsupportedGraphError("Input layout does not satisfy the compiled specialization")
        from .semantics import check_layouts

        check_layouts(self.program.graph, inputs)
        return device

    def check_precision(self, device):
        check_precision(self.program.matrix_types, device)
        if self.program.autocast_sensitive and device.type == "npu" and torch.is_autocast_enabled("npu"):
            raise UnsupportedGraphError("autocast changes the calculation precision")

    def __call__(self, *inputs):
        return self.execute(inputs, self.check_context(inputs))

    def _constants_on(self, device):
        if device not in self._device_constants:
            with self._constant_lock:
                if device not in self._device_constants:
                    # Blocking transfers complete before publication to other streams.
                    self._device_constants[device] = {
                        ref: torch.from_dlpack(data).to(device=device) for ref, data in self.constants.items()
                    }
        return self._device_constants[device]

    def execute(self, inputs, device):
        """Execute after checking the signature. Never retain a caller's tensor."""
        values = dict(zip(self.program.graph.inputs, inputs, strict=True))
        if self.constants:
            values.update(self._constants_on(device))
            register_inputs(values.values(), device)
            # Handwritten Relax may return a constant or its views. Keep their
            # aliasing within one call without exposing cached storage to writes.
            for ref in self._returned_constants:
                values[ref] = values[ref].clone()
        else:
            register_inputs(inputs, device)
        copies = {}
        for group, kernel, drops in self._steps:
            if kernel is None:
                (ref,) = group.inputs
                source = values[ref]
                spec = group.root.spec
                if ref.spec.transpose != spec.transpose:
                    values[group.root] = source.t()
                else:
                    values[group.root] = source.view(spec.shape)
                    if group.root.attrs == ("fresh",):
                        values[group.root] = values[group.root].detach()
                del source
            else:
                args = []
                x = None
                for ref in group.inputs:
                    x = values[ref]
                    if x.device != device:
                        if ref not in copies:
                            copies[ref] = x.to(device, non_blocking=True)
                        x = copies[ref]
                    args.append(x.t() if ref.spec.transpose else x)
                for out in group.outputs:
                    result = torch.empty(out.spec.physical, dtype=out.spec.torch_dtype, device=device)
                    args.append(result)
                    values[out] = result.t() if out.spec.transpose else result
                kernel(*args)
                del args, result, x
            for value in drops:
                del values[value]
                copies.pop(value, None)
        return transform(self.program.graph.outputs, values.__getitem__)

    def rebind(self, select):
        """Replace each distinct executable without changing the storage plan."""
        from copy import copy

        result = copy(self)
        kernels = {}
        for fn, (_, kernel, _) in zip(self.program.functions, self._steps, strict=True):
            if fn is not None and fn not in kernels:
                kernels[fn] = select(kernel, fn)
        result._bind(kernels)
        return result


def build_runner(
    mod: tvm.IRModule,
    config: GraphConfig | None = None,
    *,
    kernel_compiler: Callable[[tirx.PrimFunc, GraphConfig], Callable] | None = None,
    kernel_pool: KernelPool | None = None,
) -> TorchGraphRunner:
    from .exchange import read

    program = read(mod)
    if kernel_compiler is None and any(g.root.op == "relax" for g in program.groups):
        raise UnsupportedScheduleError("Exported Relax operators without a device schedule require kernel_compiler")
    return TorchGraphRunner(program, config or GraphConfig(), kernel_pool or KernelPool(), kernel_compiler, mod)
