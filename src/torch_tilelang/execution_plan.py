"""Lower a legalized Relax function to reusable Torch storage and launch instructions.

The plan owns no caller tensors and contains no compiled kernels. A schedule
trial can bind a different ordered launch table to exactly the same plan.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from operator import itemgetter

import torch
from tilelang import tvm
from tvm import relax, tirx

from .errors import UnsupportedGraphError
from .layout import (
    CPU_TRANSPOSE_OUTPUTS_ATTR, KERNEL_ALIGNMENT_ATTR, OFFSET_ALIGNMENT_ATTR, RESHAPE_OUTPUT_SYMBOL,
    RESHAPE_SYMBOLS, TIR_TRANSPOSE_ATTR, TRANSPOSE_INPUTS_ATTR, TRANSPOSE_LAYOUT_ERROR_ATTR,
    TRANSPOSE_OUTPUTS_ATTR, TRANSPOSE_VIEWS_ATTR, TRANSPOSE_VIEW_SYMBOL, storage_op,
)
from .validation import reduction_flags


_TORCH_DTYPES = {
    "float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32,
    "int32": torch.int32, "int64": torch.int64,
}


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
    if dtype not in _TORCH_DTYPES:
        raise UnsupportedGraphError(f"Unsupported graph tensor dtype {dtype}")
    return _TORCH_DTYPES[dtype]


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


def _read_operands(slots, transposed):
    """Bind slot positions, never the tensors supplied by a particular invocation."""
    if transposed:
        def read(values):
            buffers = [values[i] for i in slots]
            for i in transposed:
                buffers[i] = buffers[i].t()
            return tuple(buffers)
        return read
    if len(slots) > 1:
        return itemgetter(*slots)
    if slots:
        return lambda values: (values[slots[0]],)
    return lambda values: ()


@dataclass(frozen=True, slots=True)
class KernelVariant:
    """Physical buffer order distinguishes uses of the same logical PrimFunc."""

    name: str
    transposed: tuple[int, ...]

    @property
    def label(self):
        if not self.transposed:
            return self.name
        return f"{self.name}[T{','.join(map(str, self.transposed))}]"

    def specialize(self, func, alignment):
        if func.attrs is None or "global_symbol" not in func.attrs:
            func = func.with_attr("global_symbol", self.name)
        if alignment:
            func = func.with_attr(KERNEL_ALIGNMENT_ATTR, alignment)
        if self.transposed:
            func = func.with_attr(TIR_TRANSPOSE_ATTR, self.transposed)
        return func


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    input_specs: tuple[_TensorSpec, ...]
    input_layouts: tuple[_BufferLayout, ...]
    reshape_inputs: tuple[int, ...]
    constants: dict[relax.Constant, torch.Tensor]
    output_specs: dict[relax.Call, tuple[_TensorSpec, ...]]
    functions: dict[KernelVariant, tirx.PrimFunc]
    launches: tuple[tuple[KernelVariant, relax.Call], ...]
    steps: tuple[tuple[int, Callable, tuple[int, ...]], ...]
    result_slot: int
    has_reduction: bool
    output_reductions: tuple[bool, ...]


def _input_layouts(attrs, count):
    widths = tuple(map(int, attrs.get(OFFSET_ALIGNMENT_ATTR, (0,) * count)))
    if len(widths) != count or any(width not in (0, 1, 4) for width in widths):
        raise UnsupportedGraphError("Invalid graph input alignment metadata")
    transposed = _layout_indices(attrs, TRANSPOSE_INPUTS_ATTR, count)
    return tuple(_BufferLayout(width, i in transposed) for i, width in enumerate(widths))


def _check_return(info):
    if isinstance(info, relax.TupleStructInfo):
        for field in info.fields:
            _check_return(field)
    else:
        _TensorSpec.from_struct_info(info)


def _kernel_abi(mod, call):
    """Validate the logical buffers before applying any physical transposes."""
    if not isinstance(call.op, tvm.ir.Op) or call.op.name != "relax.call_tir":
        raise UnsupportedGraphError(f"Unsupported graph runtime call {call.op}")
    if len(call.args) != 2 or not isinstance(call.args[0], tvm.ir.GlobalVar):
        raise UnsupportedGraphError("Graph call_tir requires tensor-only arguments")
    if not isinstance(call.args[1], relax.Tuple):
        raise UnsupportedGraphError("Graph call_tir arguments must be a tuple")
    func = mod[call.args[0]]
    if not isinstance(func, tirx.PrimFunc):
        raise UnsupportedGraphError("Graph call_tir must reference a PrimFunc")
    inputs = call.args[1].fields
    info = call.struct_info
    results = info.fields if isinstance(info, relax.TupleStructInfo) else (info,)
    if len(func.params) != len(inputs) + len(results):
        raise UnsupportedGraphError("Graph kernel ABI must contain input buffers followed by output buffers")
    buffers = func.buffer_map
    specs = tuple(_TensorSpec.from_struct_info(field) for field in results)
    arguments = tuple(_TensorSpec.from_struct_info(field.struct_info) for field in inputs)
    for index, (param, spec) in enumerate(zip(func.params, (*arguments, *specs), strict=True)):
        if param not in buffers:
            raise UnsupportedGraphError("Graph kernels with scalar parameters are not supported")
        buffer = buffers[param]
        shape = tuple(dim.value if isinstance(dim, tirx.IntImm) else None for dim in buffer.shape)
        if shape != spec.shape or _torch_dtype(buffer.dtype) != spec.dtype:
            raise UnsupportedGraphError(
                f"Graph kernel ABI mismatch for {call.args[0].name_hint} buffer {index}: "
                f"Relax expects {spec.shape} {spec.dtype}, PrimFunc declares {shape} {buffer.dtype}"
            )
    return specs


def _launch_step(position, read, specs, transposed, returns_tuple):
    allocations = []
    for i, spec in enumerate(specs):
        shape = spec.shape
        if i in transposed:
            if len(shape) != 2 or min(shape) <= 1:
                raise UnsupportedGraphError("Transposed graph outputs require a non-degenerate matrix")
            shape = shape[::-1]
        allocations.append((shape, spec.dtype))

    if not returns_tuple:
        shape, dtype = allocations[0]

        def launch(values, device, kernels):
            output = torch.empty(shape, dtype=dtype, device=device)
            kernels[position](*(read(values) + (output,)))
            return output.t() if transposed else output

        return launch

    def launch_many(values, device, kernels):
        outputs = tuple(torch.empty(shape, dtype=dtype, device=device) for shape, dtype in allocations)
        kernels[position](*(read(values) + outputs))
        if transposed:
            outputs = tuple(out.t() if i in transposed else out for i, out in enumerate(outputs))
        return outputs

    return launch_many


class _PlanBuilder:
    """Assign slots and validate each expression where its inputs are known."""

    def __init__(self, mod, native):
        self.mod = mod
        self.main = mod["main"]
        if not isinstance(self.main, relax.Function):
            raise UnsupportedGraphError("A graph requires a Relax main function")
        _check_return(self.main.ret_struct_info)
        self.attrs = self.main.attrs if self.main.attrs is not None else {}
        self.transposed_returns = _transposed_return_buffers(self.main, native=native)
        self.variables = {param: i for i, param in enumerate(self.main.params)}
        self.inputs = tuple(_TensorSpec.from_struct_info(param.struct_info) for param in self.main.params)
        self.layouts = list(_input_layouts(self.attrs, len(self.inputs)))
        self.last_use = [-1] * len(self.inputs)
        self.steps = []
        self.reshape_inputs = set()
        self.kernel_outputs = set()
        self.constants = {}
        self.constant_slots = {}
        self.staged = {}
        self.output_specs = {}
        self.widths = {}
        self.launches = []

    def emit(self, reads, execute, layout=_DENSE):
        destination = len(self.layouts)
        position = len(self.steps)
        self.layouts.append(layout)
        self.steps.append((destination, execute))
        self.last_use.append(position)
        for slot in reads:
            self.last_use[slot] = position
        return destination

    def build(self):
        result = self.visit(self.main.body)
        # A packed tuple or view takes ownership before its source slot expires.
        releases = [[] for _ in self.steps]
        for slot, index in enumerate(self.last_use):
            if slot != result and index >= 0:
                releases[index].append(slot)
        steps = tuple((dest, run, tuple(dead)) for (dest, run), dead in zip(self.steps, releases, strict=True))
        functions = {key: key.specialize(self.mod[key.name], width) for key, width in self.widths.items()}
        has_reduction, output_reductions = reduction_flags(self.mod)
        return ExecutionPlan(
            input_specs=self.inputs,
            input_layouts=tuple(self.layouts[:len(self.inputs)]),
            reshape_inputs=tuple(sorted(self.reshape_inputs)),
            constants=self.constants,
            output_specs=self.output_specs,
            functions=functions,
            launches=tuple(self.launches),
            steps=steps,
            result_slot=result,
            has_reduction=has_reduction,
            output_reductions=output_reductions,
        )

    def visit(self, expr):
        if isinstance(expr, relax.Var):
            return self.variables[expr]
        if isinstance(expr, relax.SeqExpr):
            for block in expr.blocks:
                for binding in block.bindings:
                    if not isinstance(binding, relax.VarBinding):
                        raise UnsupportedGraphError("Graph runtime does not support MatchCast bindings")
                    self.variables[binding.var] = self.visit(binding.value)
            return self.visit(expr.body)
        if isinstance(expr, relax.Constant):
            if expr not in self.constant_slots:
                _TensorSpec.from_struct_info(expr.struct_info)
                source = self.constants[expr] = torch.from_dlpack(expr.data)
                self.constant_slots[expr] = self.emit((), lambda values, device, kernels: source.to(device=device))
            return self.constant_slots[expr]
        if isinstance(expr, relax.Tuple):
            fields = tuple(self.visit(field) for field in expr.fields)
            read = _read_operands(fields, ())
            layout = tuple(self.layouts[i] for i in fields)
            return self.emit(fields, lambda values, device, kernels: read(values), layout)
        if isinstance(expr, relax.TupleGetItem):
            source = self.visit(expr.tuple_value)
            index = int(expr.index)
            return self.emit((source,), lambda values, device, kernels: values[source][index], self.layouts[source][index])
        if isinstance(expr, relax.Call):
            op = storage_op(expr)
            if op is not None:
                return self.view(expr, op)
            return self.kernel(expr)
        raise UnsupportedGraphError(f"Unsupported graph expression {type(expr).__name__}")

    def view(self, expr, op):
        source = self.visit(expr.args[1])
        layout = self.layouts[source]
        original = _TensorSpec.from_struct_info(expr.args[1].struct_info)
        result = _TensorSpec.from_struct_info(expr.struct_info)
        if op in RESHAPE_SYMBOLS:
            if original.dtype != result.dtype or math.prod(original.shape) != math.prod(result.shape):
                raise UnsupportedGraphError("Reshape view requires matching element count and dtype")
            if layout != _DENSE:
                raise UnsupportedGraphError("Reshape view requires a dense contiguous input")
            shape = result.shape
            if op == RESHAPE_OUTPUT_SYMBOL:
                if source not in self.kernel_outputs:
                    raise UnsupportedGraphError("Output reshape requires a fresh kernel result")
                # Hide the private 2-D base while keeping its allocation.
                return self.emit((source,), lambda values, device, kernels: values[source].view(shape).detach())
            if source < len(self.inputs):
                self.reshape_inputs.add(source)
            return self.emit((source,), lambda values, device, kernels: values[source].view(shape))
        if op != TRANSPOSE_VIEW_SYMBOL or not self.attrs.get(TRANSPOSE_VIEWS_ATTR):
            raise UnsupportedGraphError("Transpose view instruction requires graph layout metadata")
        if len(original.shape) != 2 or min(original.shape) <= 1 or result != _TensorSpec(original.shape[::-1], original.dtype):
            raise UnsupportedGraphError("Transpose view requires a non-degenerate matrix with swapped output dimensions")

        def transpose(values, device, kernels):
            value = values[source]
            if value.storage_offset() != 0:
                raise ValueError("Transpose view source requires zero storage offset")
            return value.t()

        return self.emit((source,), transpose, _BufferLayout(layout.alignment, not layout.transposed))

    def operand(self, source, field):
        # Keep the original for views and graph results. Only kernel reads
        # stage a CPU index vector, once per value and invocation.
        if field.struct_info.dtype not in ("int32", "int64"):
            return source
        if source not in self.staged:
            def stage(values, device, kernels):
                value = values[source]
                return value if value.device == device else value.to(device)

            self.staged[source] = self.emit((source,), stage)
        return self.staged[source]

    def kernel(self, expr):
        specs = self.output_specs[expr] = _kernel_abi(self.mod, expr)
        fields = expr.args[1].fields
        inputs = tuple(self.visit(field) for field in fields)
        layouts = tuple(self.layouts[i] for i in inputs)
        transposed = tuple(i for i, layout in enumerate(layouts) if layout.transposed)
        outputs = tuple(i for i in range(len(specs)) if (expr, i) in self.transposed_returns)
        key = KernelVariant(expr.args[0].name_hint, transposed + tuple(len(inputs) + i for i in outputs))
        # A shared variant must respect the narrowest read of every launch.
        width = self.widths.get(key, 0)
        for layout in layouts:
            if layout.alignment:
                width = min(width or 4, layout.alignment)
        self.widths[key] = width

        operands = tuple(self.operand(i, field) for i, field in zip(inputs, fields, strict=True))
        read = _read_operands(operands, transposed)
        returns_tuple = isinstance(expr.struct_info, relax.TupleStructInfo)
        execute = _launch_step(len(self.launches), read, specs, outputs, returns_tuple)
        self.launches.append((key, expr))
        result_layouts = tuple(_BufferLayout(transposed=i in outputs) for i in range(len(specs)))
        slot = self.emit(operands, execute, result_layouts if returns_tuple else result_layouts[0])
        if not returns_tuple:
            self.kernel_outputs.add(slot)
        return slot


def build_execution_plan(mod: tvm.IRModule, *, native: bool) -> ExecutionPlan:
    return _PlanBuilder(mod, native).build()
