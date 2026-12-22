"""A small Relax executor whose GM tensor allocations belong to Torch.

This executes a statically legalized graph. It deliberately does not use a VM
storage allocator or convert live NPU tensors through TVM's DeviceAPI.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import torch

from tilelang import tvm
from tvm import relax, tirx

from .debug import record
from .config import GraphConfig, _DeviceConfig, device_vector_cores
from .frontend import ASCEND_SCALAR_ROUNDING_ATTR, FP32_MATMUL_ATTR, NPU_AUTOCAST_ATTR, UnsupportedGraphError
from .fx_ops import autocast_dtype, check_fp32_matmul, is_plain_reshape_source, is_plain_tensor
from .guards import GuardPlan, check_guards
from .layout import (
    CPU_TRANSPOSE_OUTPUTS_ATTR, KERNEL_ALIGNMENT_ATTR, OFFSET_ALIGNMENT_ATTR, TIR_TRANSPOSE_ATTR, TRANSPOSE_INPUTS_ATTR,
    TRANSPOSE_LAYOUT_ERROR_ATTR, TRANSPOSE_OUTPUTS_ATTR,
    RESHAPE_OUTPUT_SYMBOL, RESHAPE_SYMBOLS, STORAGE_SYMBOLS, TRANSPOSE_VIEWS_ATTR, TRANSPOSE_VIEW_SYMBOL,
    accepts_input_device, compute_device, input_layout_reason, input_offset_alignment, is_dense_transpose, storage_op,
)
from .compat.tilelang import (
    compile_kernel as compile_scheduled_kernel,
    describe_kernel,
    resolve_graph_context as _resolve_graph_context,
    resolved_config as _resolved_config,
)


def _shape(shape) -> tuple[int, ...]:
    if not isinstance(shape, relax.ShapeExpr):
        raise UnsupportedGraphError("Graph tensors require static shapes")
    result = []
    for extent in shape.values:
        if not isinstance(extent, tirx.IntImm) or extent.value <= 0:
            raise UnsupportedGraphError("Graph tensors require positive static dimensions")
        result.append(int(extent.value))
    return tuple(result)


def _torch_dtype(dtype: str) -> torch.dtype:
    dtype_map = {
        "float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32,
        "int32": torch.int32, "int64": torch.int64,
    }
    if dtype not in dtype_map:
        raise UnsupportedGraphError(f"Unsupported graph tensor dtype {dtype}")
    return dtype_map[dtype]


@dataclass(frozen=True)
class _TensorSpec:
    shape: tuple[int, ...]
    dtype: torch.dtype

    @classmethod
    def from_struct_info(cls, info):
        if not isinstance(info, relax.TensorStructInfo):
            raise UnsupportedGraphError("Graph kernel arguments and outputs must be tensors")
        return cls(_shape(info.shape), _torch_dtype(info.dtype))


@dataclass(frozen=True)
class _BufferLayout:
    alignment: int = 0
    transposed: bool = False


_DENSE = _BufferLayout()


def _layout_indices(attrs, name, count):
    if attrs is None or name not in attrs:
        return set()
    indices = tuple(map(int, attrs[name]))
    if len(set(indices)) != len(indices) or any(i < 0 or i >= count for i in indices):
        raise UnsupportedGraphError(f"Invalid graph layout indices for {name}")
    return set(indices)


def _transposed_return_buffers(main, *, native):
    """Resolve flattened result indices to their producing call_tir buffers."""
    attrs = main.attrs
    if attrs is None:
        return set()
    device = "npu" if native else "cpu"
    error = attrs.get(TRANSPOSE_LAYOUT_ERROR_ATTR, {}).get(device)
    if error is not None:
        raise UnsupportedGraphError(str(error))
    layout_attr = CPU_TRANSPOSE_OUTPUTS_ATTR if not native and CPU_TRANSPOSE_OUTPUTS_ATTR in attrs else TRANSPOSE_OUTPUTS_ATTR
    if layout_attr not in attrs and not attrs.get(TRANSPOSE_VIEWS_ATTR):
        return set()
    bindings = relax.analysis.get_var2val(main)

    def paths(info, prefix=()):
        if isinstance(info, relax.TupleStructInfo):
            for i, field in enumerate(info.fields):
                yield from paths(field, (*prefix, i))
        else:
            yield prefix

    def producer(expr, path, flipped=False):
        if isinstance(expr, relax.SeqExpr):
            return producer(expr.body, path, flipped)
        if isinstance(expr, relax.Var) and expr in bindings:
            return producer(bindings[expr], path, flipped)
        if isinstance(expr, relax.TupleGetItem):
            return producer(expr.tuple_value, (int(expr.index), *path), flipped)
        if isinstance(expr, relax.Tuple):
            return producer(expr.fields[path[0]], path[1:], flipped)
        if storage_op(expr) == TRANSPOSE_VIEW_SYMBOL:
            return producer(expr.args[1], path, not flipped)
        return (expr, path[0] if path else 0), flipped

    leaves = list(paths(main.ret_struct_info))
    selected = _layout_indices(attrs, layout_attr, len(leaves))
    layouts = {}
    for i, path in enumerate(leaves):
        key, flipped = producer(main.body, path)
        transposed = (i in selected) != flipped
        if layouts.setdefault(key, transposed) != transposed:
            raise UnsupportedGraphError("Aliased graph outputs require identical layouts")
    return {key for key, transposed in layouts.items() if transposed}


def _compile_kernel(func: tirx.PrimFunc, config: GraphConfig, *, alternatives=None, device="npu") -> Callable:
    from .schedules.ascend.schedule import schedule_primfunc

    scheduled = schedule_primfunc(func, config, alternatives=alternatives, device=device)
    return compile_scheduled_kernel(scheduled, config)


class KernelPool:
    """Reuse native kernels for one partition search, after layout specialization."""

    def __init__(self, device=None):
        self._device = device
        self._vector_cores = device_vector_cores(device)
        self._entries = {}
        self._alternatives = {}
        self.hits = 0
        self.misses = 0

    def compile(self, func, config):
        if self._vector_cores is not None and type(config) is GraphConfig:
            config = _DeviceConfig(**vars(config), vector_cores=self._vector_cores)
        key = (config, tvm.ir.structural_hash(func))
        bucket = self._entries.setdefault(key, [])
        for previous, kernel in bucket:
            if tvm.ir.structural_equal(previous, func):
                self.hits += 1
                return kernel
        self.misses += 1
        if isinstance(config, _DeviceConfig):
            alternatives = []
            kernel = _compile_kernel(func, config, alternatives=alternatives, device=self._device)
            if alternatives:
                self._alternatives[id(kernel)], = alternatives
        elif self._device is not None and self._device.type == "npu":
            kernel = _compile_kernel(func, config, device=self._device)
        else:
            kernel = _compile_kernel(func, config)
        bucket.append((func, kernel))
        return kernel

    def schedule_groups(self, runner):
        """All launches of one compiled kernel must use the same schedule."""
        groups = {}
        for position, kernel in enumerate(runner._launches):
            if id(kernel) in self._alternatives:
                groups.setdefault(id(kernel), []).append(position)
        return groups

    def alternative(self, runner, choices=None):
        """Rebind selected kernels without changing the graph or its ABI."""
        if not self._alternatives or not (choices or self.schedule_groups(runner)):
            return None

        def compile_variant(func, config):
            kernel = self.compile(func, config)
            key = id(kernel)
            if key in self._alternatives and (choices is None or key in choices):
                return self.compile(func, self._alternatives[key])
            return kernel

        return TorchGraphRunner(runner.mod, runner.config, native_compiler=compile_variant)


def _record_input_stream(inputs, device):
    """Keep inputs alive on the consuming stream for either execution plan."""
    if device.type == "npu":
        stream = torch.npu.current_stream(device)
        for value in inputs:
            if value.device == device:
                value.record_stream(stream)


class NativeRunner:
    """Replay the pure, pre-rewrite FX region with the same partition ABI."""

    execution_backend = "torch"
    uses_native = True
    kernel_names: tuple[str, ...] = ()

    def __init__(self, reference, reshape_inputs, device):
        self.device = device
        self.forward = reference.forward
        self.reshape_inputs = reshape_inputs

    @property
    def kernel_count(self):
        # Unknown until the same capture as the competing plan succeeds.
        return len(self.kernel_names) or None

    def __call__(self, *args):
        _record_input_stream(args, self.device)
        return self.forward(*args)


class TorchGraphRunner:
    """Execute precompiled kernels and explicit Torch storage-sharing views.

    Compilation is eager when constructing the runner. Runtime failures from a
    kernel are propagated; the executor never retries after a device error.
    """

    def __init__(self, mod: tvm.IRModule, config: GraphConfig, kernel_compiler: Callable | None = None,
                 *, native_compiler: Callable | None = None):
        self.mod = mod
        # An injected compiler can run on builds without Ascend support.
        self._requires_npu = kernel_compiler is None
        self.backend_context = _resolve_graph_context(config) if self._requires_npu else None
        self.config = _resolved_config(config, self.backend_context) if self.backend_context is not None else config
        self.main = mod["main"]
        if not isinstance(self.main, relax.Function):
            raise UnsupportedGraphError("A graph requires a Relax main function")

        def check_return(info):
            if isinstance(info, relax.TupleStructInfo):
                for field in info.fields:
                    check_return(field)
            else:
                _TensorSpec.from_struct_info(info)

        check_return(self.main.ret_struct_info)
        self.input_specs = tuple(_TensorSpec.from_struct_info(param.struct_info) for param in self.main.params)
        attrs = self.main.attrs
        self.input_alignments = (
            tuple(map(int, attrs[OFFSET_ALIGNMENT_ATTR]))
            if attrs is not None and OFFSET_ALIGNMENT_ATTR in attrs else (0,) * len(self.input_specs)
        )
        if len(self.input_alignments) != len(self.input_specs) or any(a not in (0, 1, 4) for a in self.input_alignments):
            raise UnsupportedGraphError("Invalid graph input alignment metadata")
        transposed = _layout_indices(attrs, TRANSPOSE_INPUTS_ATTR, len(self.input_specs))
        self._input_layouts = tuple(_BufferLayout(width, i in transposed) for i, width in enumerate(self.input_alignments))
        self.has_transposed_inputs = bool(transposed)
        self.has_transpose_views = bool(attrs is not None and attrs.get(TRANSPOSE_VIEWS_ATTR))
        self._requires_ascend_scalar_rounding = bool(attrs is not None and attrs.get(ASCEND_SCALAR_ROUNDING_ATTR))
        self._npu_autocast = attrs.get(NPU_AUTOCAST_ATTR) if attrs is not None else None
        self.requires_fp32_matmul = bool(attrs is not None and attrs.get(FP32_MATMUL_ATTR))
        self._uses_cpu_output_layout = not self._requires_npu and attrs is not None and CPU_TRANSPOSE_OUTPUTS_ATTR in attrs
        self._requires_compact_inputs = any(self.input_alignments) or self.has_transposed_inputs or self.has_transpose_views
        self.kernels = {}
        self.output_specs = {}
        self.constants = {}
        from .fusion import reduction_flags

        self.has_reduction, self.output_reductions = reduction_flags(mod)
        compiler = kernel_compiler
        if compiler is None:
            compiler = native_compiler if native_compiler is not None else _compile_kernel
        pending_kernels = {}

        def check(expr):
            if isinstance(expr, relax.Call):
                op = storage_op(expr)
                if op in RESHAPE_SYMBOLS:
                    source = _TensorSpec.from_struct_info(expr.args[1].struct_info)
                    result = _TensorSpec.from_struct_info(expr.struct_info)
                    if source.dtype != result.dtype or math.prod(source.shape) != math.prod(result.shape):
                        raise UnsupportedGraphError("Reshape view requires matching element count and dtype")
                    return
                if op == TRANSPOSE_VIEW_SYMBOL:
                    if not self.has_transpose_views:
                        raise UnsupportedGraphError("Transpose view instruction requires graph layout metadata")
                    source = _TensorSpec.from_struct_info(expr.args[1].struct_info)
                    result = _TensorSpec.from_struct_info(expr.struct_info)
                    if len(source.shape) != 2 or min(source.shape) <= 1 or result != _TensorSpec(source.shape[::-1], source.dtype):
                        raise UnsupportedGraphError("Transpose view requires a non-degenerate matrix with swapped output dimensions")
                    return
                if not isinstance(expr.op, tvm.ir.Op) or expr.op.name != "relax.call_tir":
                    raise UnsupportedGraphError(f"Unsupported graph runtime call {expr.op}")
                if len(expr.args) != 2 or not isinstance(expr.args[0], tvm.ir.GlobalVar):
                    raise UnsupportedGraphError("Graph call_tir requires tensor-only arguments")
                if not isinstance(expr.args[1], relax.Tuple):
                    raise UnsupportedGraphError("Graph call_tir arguments must be a tuple")
                name = expr.args[0].name_hint
                func = mod[expr.args[0]]
                if not isinstance(func, tirx.PrimFunc):
                    raise UnsupportedGraphError("Graph call_tir must reference a PrimFunc")
                info = expr.struct_info
                infos = list(info.fields) if isinstance(info, relax.TupleStructInfo) else [info]
                specs = tuple(_TensorSpec.from_struct_info(item) for item in infos)
                if len(func.params) != len(expr.args[1].fields) + len(specs):
                    raise UnsupportedGraphError("Graph kernel ABI must contain input buffers followed by output buffers")
                if any(param not in func.buffer_map for param in func.params):
                    raise UnsupportedGraphError("Graph kernels with scalar parameters are not supported")
                self.output_specs[expr] = specs
                if name not in pending_kernels:
                    if func.attrs is None or "global_symbol" not in func.attrs:
                        func = func.with_attr("global_symbol", name)
                    pending_kernels[name] = func
            elif isinstance(expr, relax.ExternFunc) and expr.global_symbol in STORAGE_SYMBOLS:
                pass  # Validated together with its call.
            elif isinstance(expr, relax.Constant):
                _TensorSpec.from_struct_info(expr.struct_info)
                self.constants[expr] = torch.from_dlpack(expr.data)
            elif isinstance(expr, relax.ShapeExpr):
                _shape(expr)
            elif isinstance(expr, relax.SeqExpr):
                for block in expr.blocks:
                    for binding in block.bindings:
                        if not isinstance(binding, relax.VarBinding):
                            raise UnsupportedGraphError("Graph runtime does not support MatchCast bindings")
            elif not isinstance(expr, relax.Var | relax.Tuple | relax.TupleGetItem | relax.Function | tvm.ir.Op | tvm.ir.GlobalVar):
                raise UnsupportedGraphError(f"Unsupported graph runtime expression {type(expr).__name__}")

        relax.analysis.post_order_visit(self.main.body, check)
        compiled_kernels = {}
        guards = GuardPlan(pending_kernels, self.main)
        transposed_returns = _transposed_return_buffers(self.main, native=self._requires_npu)
        variants, launches = self._build_execution_plan(compiled_kernels, transposed_returns, guards)
        self.kernel_count = len(launches)
        self._input_guards = guards.input_guards
        self.has_runtime_guards = guards.has_guards
        # Compile outside the FFI visitor callback: this preserves the Python
        # exception type and keeps toolchain invocation outside IR traversal.
        for (name, transpose_indices), alignment in variants.items():
            func = pending_kernels[name]
            if alignment:
                func = func.with_attr(KERNEL_ALIGNMENT_ATTR, alignment)
            if transpose_indices:
                func = func.with_attr(TIR_TRANSPOSE_ATTR, transpose_indices)
            try:
                kernel = compiler(func, self.config)
            except Exception as exc:
                record("candidate", self, failed=name, error=f"{type(exc).__name__}: {exc}")
                raise
            actual_context = getattr(kernel, "backend_context", None)
            if actual_context is not None:
                if self.backend_context is not None and actual_context.module.name != self.target_backend:
                    raise UnsupportedGraphError(
                        f"Expected graph target {self.target_backend!r}, got {actual_context.module.name!r} for kernel {name!r}"
                    )
                self.backend_context = actual_context
            compiled_kernels[name, transpose_indices] = kernel
            label = f"{name}[T{','.join(map(str, transpose_indices))}]" if transpose_indices else name
            self.kernels[label] = kernel
        # One compiled variant can be launched repeatedly. Keep plan order.
        self._launches = tuple(compiled_kernels[key] for key in launches)
        record("candidate", self)

    @property
    def target_backend(self) -> str | None:
        return self.backend_context.module.name if self.backend_context is not None else None

    @property
    def execution_backend(self) -> str | None:
        return self.backend_context.execution_backend.name if self.backend_context is not None else None

    @cached_property
    def kernel_reports(self):
        """Read ABI metadata only when the backend reports the selected plan."""
        return tuple(report for kernel in self._launches if (report := describe_kernel(kernel)) is not None)

    def _build_execution_plan(self, kernels, transposed_returns, guards):
        """Resolve IR once into Python operations and integer value slots."""
        variables = {param: index for index, param in enumerate(self.main.params)}
        reshape_inputs = set()
        kernel_outputs = set()
        constants = {}
        staged = {}
        steps = []
        # Internal temporaries may use row-major storage. Observable outputs
        # retain their Torch layout through subsequent uses and tuple aliases.
        slot_layouts = {i: layout for i, layout in enumerate(self._input_layouts) if layout != _DENSE}
        variants = {}
        launches = []

        def emit(reads, execute):
            destination = len(self.input_specs) + len(steps)
            steps.append((destination, reads, execute))
            return destination

        def kernel_operand(source, field):
            # Only kernel reads need a device copy. Keep the original slot for
            # host views, returns and guards, and share one copy per invocation.
            if field.struct_info.dtype not in ("int32", "int64"):
                return source
            if source not in staged:
                def stage(values, device):
                    value = values[source]
                    return value if value.device == device else value.to(device)

                staged[source] = emit((source,), stage)
            return staged[source]

        def compile_call(expr, inputs):
            specs = self.output_specs[expr]
            input_layouts = tuple(slot_layouts.get(index, _DENSE) for index in inputs)
            transposed_inputs = tuple(i for i, layout in enumerate(input_layouts) if layout.transposed)
            transposed_outputs = tuple(i for i in range(len(specs)) if (expr, i) in transposed_returns)
            buffer_indices = transposed_inputs + tuple(len(inputs) + i for i in transposed_outputs)
            key = (expr.args[0].name_hint, buffer_indices)
            launches.append(key)
            record("launch", self, expr)
            width = variants.get(key, 0)
            for layout in input_layouts:
                if layout.alignment:
                    width = min(width or 4, layout.alignment)
            variants[key] = width

            local_guards = guards.bind(key[0], inputs)
            operands = tuple(kernel_operand(index, field) for index, field in zip(inputs, expr.args[1].fields))
            allocations = []
            for i, spec in enumerate(specs):
                shape = spec.shape
                if i in transposed_outputs:
                    if len(shape) != 2 or min(shape) <= 1:
                        raise UnsupportedGraphError("Transposed graph outputs require a non-degenerate matrix")
                    shape = shape[::-1]
                allocations.append((shape, spec.dtype))
            returns_tuple = isinstance(expr.struct_info, relax.TupleStructInfo)

            def launch(values, device):
                if local_guards:
                    check_guards(local_guards, values)
                outputs = tuple(torch.empty(shape, dtype=dtype, device=device) for shape, dtype in allocations)
                if transposed_inputs:
                    buffers = [values[index] for index in operands]
                    for i in transposed_inputs:
                        buffers[i] = buffers[i].t()
                    kernels[key](*buffers, *outputs)
                else:
                    kernels[key](*(values[index] for index in operands), *outputs)
                if transposed_outputs:
                    outputs = tuple(out.t() if i in transposed_outputs else out for i, out in enumerate(outputs))
                return outputs if returns_tuple else outputs[0]

            slot = emit(operands + tuple(guard.slot for guard in local_guards), launch)
            if not returns_tuple:
                kernel_outputs.add(slot)
            if transposed_outputs:
                layouts = tuple(_BufferLayout(transposed=i in transposed_outputs) for i in range(len(specs)))
                slot_layouts[slot] = layouts if returns_tuple else layouts[0]
            return slot

        def compile_expr(expr):
            if isinstance(expr, relax.Var):
                return variables[expr]
            if isinstance(expr, relax.Constant):
                if expr not in constants:
                    source = self.constants[expr]

                    def load(values, device):
                        return source.to(device=device)

                    constants[expr] = emit((), load)
                return constants[expr]
            if isinstance(expr, relax.Tuple):
                fields = tuple(compile_expr(field) for field in expr.fields)

                def pack(values, device):
                    return tuple(values[index] for index in fields)

                slot = emit(fields, pack)
                if any(index in slot_layouts for index in fields):
                    slot_layouts[slot] = tuple(slot_layouts.get(index, _DENSE) for index in fields)
                return slot
            if isinstance(expr, relax.TupleGetItem):
                source = compile_expr(expr.tuple_value)
                index = int(expr.index)

                def getitem(values, device):
                    return values[source][index]

                slot = emit((source,), getitem)
                if source in slot_layouts:
                    layout = slot_layouts[source][index]
                    if layout != _DENSE:
                        slot_layouts[slot] = layout
                return slot
            if isinstance(expr, relax.Call):
                op = storage_op(expr)
                if op in RESHAPE_SYMBOLS:
                    source = compile_expr(expr.args[1])
                    if slot_layouts.get(source, _DENSE) != _DENSE:
                        raise UnsupportedGraphError("Reshape view requires a dense contiguous input")
                    shape = _TensorSpec.from_struct_info(expr.struct_info).shape
                    if op == RESHAPE_OUTPUT_SYMBOL:
                        if source not in kernel_outputs:
                            raise UnsupportedGraphError("Output reshape requires a fresh kernel result")
                        # Only the restored tensor is visible to Torch. Keep the
                        # kernel's storage without exposing its private 2-D base.
                        return emit((source,), lambda values, device: values[source].view(shape).detach())
                    if source < len(self.input_specs):
                        reshape_inputs.add(source)
                    return emit((source,), lambda values, device: values[source].view(shape))
                if op == TRANSPOSE_VIEW_SYMBOL:
                    source = compile_expr(expr.args[1])
                    layout = slot_layouts.get(source, _DENSE)

                    def transpose(values, device):
                        value = values[source]
                        if value.storage_offset() != 0:
                            raise ValueError("Transpose view source requires zero storage offset")
                        return value.t()

                    slot = emit((source,), transpose)
                    slot_layouts[slot] = _BufferLayout(layout.alignment, not layout.transposed)
                    return slot
                inputs = tuple(compile_expr(field) for field in expr.args[1].fields)
                return compile_call(expr, inputs)
            if isinstance(expr, relax.SeqExpr):
                for block in expr.blocks:
                    for binding in block.bindings:
                        variables[binding.var] = compile_expr(binding.value)
                return compile_expr(expr.body)
            raise UnsupportedGraphError(f"Unsupported graph expression {type(expr).__name__}")

        self._result_slot = compile_expr(self.main.body)
        self.reshape_inputs = tuple(sorted(reshape_inputs))
        # Aliases share slots. A value survives through its final instruction
        # consumer, including tuple packing/projection and the graph return.
        last_use = {}
        for index, (destination, reads, _) in enumerate(steps):
            last_use[destination] = index
            for slot in reads:
                last_use[slot] = index
        last_use[self._result_slot] = len(steps)
        releases = [[] for _ in steps]
        for slot, index in last_use.items():
            if index < len(steps):
                releases[index].append(slot)
        self._execution_plan = tuple((destination, execute, tuple(releases[index]))
                                     for index, (destination, _, execute) in enumerate(steps))
        self._num_slots = len(self.input_specs) + len(steps)
        return variants, launches

    def _check_reshape_inputs(self, args):
        if self.reshape_inputs and any(not is_plain_reshape_source(args[i]) for i in self.reshape_inputs):
            raise UnsupportedGraphError("Reshape views require standard tensor dispatch")

    def _check_device(self, device):
        if self._requires_npu and device.type != "npu":
            raise UnsupportedGraphError("Native Ascend graph execution requires NPU tensors")
        if self._uses_cpu_output_layout and device.type == "npu":
            raise UnsupportedGraphError("This injected runner uses CPU-specific output layouts")
        if self._requires_ascend_scalar_rounding and device.type != "npu":
            raise UnsupportedGraphError("Mixed-dtype arithmetic with a zero-dimensional tensor uses Ascend-specific rounding")
        if self.requires_fp32_matmul:
            check_fp32_matmul(device)
        if self._npu_autocast is not None and device.type == "npu":
            amp_dtype = autocast_dtype(device)
            if amp_dtype is not None and str(amp_dtype).removeprefix("torch.") != self._npu_autocast:
                raise UnsupportedGraphError(f"This graph is incompatible with NPU autocast to {amp_dtype}")

    def __call__(self, *args):
        return self._run_with_storage_formats(args, {})

    def _run_with_storage_formats(self, args, linear_storage_by_id: dict[int, bool]):
        if len(args) != len(self.input_specs):
            raise ValueError(f"Graph expects {len(self.input_specs)} inputs, got {len(args)}")
        if not args:
            raise UnsupportedGraphError("Graph execution requires at least one tensor input")
        if self.has_transpose_views and not all(is_plain_tensor(value) for value in args):
            raise ValueError("Transpose views require graph inputs with standard tensor dispatch")
        self._check_reshape_inputs(args)
        if not isinstance(args[0], torch.Tensor):
            raise ValueError("Graph inputs must be tensors")
        device = compute_device(args)
        self._check_device(device)
        for value, spec, layout in zip(args, self.input_specs, self._input_layouts):
            if (
                not isinstance(value, torch.Tensor)
                or not accepts_input_device(value, device)
                or tuple(value.shape) != spec.shape
                or value.dtype != spec.dtype
                or (layout.transposed and not is_dense_transpose(value))
                or input_layout_reason(
                    value, allow_storage_offset=bool(layout.alignment), require_compact_strides=self._requires_compact_inputs,
                    allow_transpose=layout.transposed, linear_storage_by_id=linear_storage_by_id,
                ) is not None
                # A scalar specialization can read either pointer alignment.
                or (layout.alignment != 1 and input_offset_alignment(value) != layout.alignment)
                or (value.requires_grad and torch.is_grad_enabled())
            ):
                raise ValueError("Graph input does not match its compiled shape, dtype, device, or layout")
        values = list(args) + [None] * (self._num_slots - len(args))

        # The existing kernel adapter supplies Torch's current NPU stream to
        # TVM-FFI. Keep raw Torch tensors at this boundary instead of wrapping
        # them in TVM tensors, which would bypass that exchange hook.
        context = torch.npu.device(device) if device.type == "npu" else torch.device(device)
        with context:
            _record_input_stream(args, device)
            if self._input_guards:
                check_guards(self._input_guards, values)
            for destination, execute, releases in self._execution_plan:
                values[destination] = execute(values, device)
                for slot in releases:
                    values[slot] = None
            return values[self._result_slot]


def build_runner(
    mod: tvm.IRModule,
    config: GraphConfig | None = None,
    *,
    kernel_compiler: Callable[[tirx.PrimFunc, GraphConfig], Callable] | None = None,
    kernel_pool: KernelPool | None = None,
) -> TorchGraphRunner:
    """Compile a legalized Relax graph for Torch-owned tensor execution.

    For graphs imported from CPU examples, the native compiler selects Ascend
    output layouts. An injected compiler selects the CPU reference layouts and
    can execute on NPU when the layout contracts agree. Graphs with
    Ascend-specific mixed scalar rounding require NPU inputs at execution.
    """
    native_compiler = kernel_pool.compile if kernel_pool is not None else None
    return TorchGraphRunner(mod, config or GraphConfig(), kernel_compiler, native_compiler=native_compiler)
