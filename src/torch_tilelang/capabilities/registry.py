"""Resolve trusted FX calls once and apply the same families before Relax emission."""

from __future__ import annotations

import torch

from ..errors import UnsupportedGraphError
from ..fx_embedding_bag import BAG_NAMES
from ..fx_ops import (
    CAST_METHODS, FUNCTION_NAMES, GEMM_NAMES, example_value, function_name, function_target_reason,
    gemm_precision_reason, is_device_query, is_plain_module, tensor_mutation_reason, transpose_view_input,
)
from ..layout import input_layout_reason
from .common import input_reason, output_reason
from .concat import concat
from .core import Call, CapabilityResult, SupportStatus, TensorSpec
from .elementwise import BINARY, POSITIONAL_UNARY, activation, arithmetic, require_positional_operands
from .indexing import embedding_bag, paired_index
from .inference import NATIVE_OVERLOADS, NATIVE_OPERATORS, PlanningTensor, implicit_cast, planning_output, record_result
from .matrix import addmm, linear, matmul
from .normalization import rms_norm
from .reduction import reduction
from .views import cast, dtype_operand, dtype_query, is_dtype_query, view


REDUCTIONS = {"sum", "mean", "amax", "softmax"}
MODULES = {torch.nn.ReLU: "relu", torch.nn.Softmax: "softmax", torch.nn.GELU: "gelu"}
_METHODS = {name for name in FUNCTION_NAMES if hasattr(torch.Tensor, name)} | CAST_METHODS | {"__pow__"}
RULES = {
    **dict.fromkeys(BINARY, arithmetic),
    **dict.fromkeys(POSITIONAL_UNARY | {"silu", "gelu"}, activation),
    **dict.fromkeys(GEMM_NAMES, matmul),
    **dict.fromkeys(REDUCTIONS, reduction),
    **dict.fromkeys(BAG_NAMES, embedding_bag),
    **dict.fromkeys(CAST_METHODS, cast),
    "linear": linear,
    "addmm": addmm,
    "rms_norm": rms_norm,
    "cat": concat,
    "paired_index": paired_index,
    "getitem": paired_index,
    "transpose_view": view,
    "transpose_contiguous": view,
    "reshape_contiguous": view,
    "dtype": dtype_query,
}


def _resolve(node, submodules):
    """Identify trusted calls before inferring signatures or checking backend support."""
    module = None
    if node.op == "call_module":
        module = submodules[node.target]
        if not is_plain_module(module, *MODULES) or getattr(module, "inplace", False):
            raise UnsupportedGraphError("native opaque or in-place module")
        name = MODULES[type(module)]
    elif node.op == "call_function" and isinstance(node.target, torch._ops.OpOverload) and node.target in NATIVE_OVERLOADS:
        # Keep the overload name distinct from any lowerable method of the same name.
        name = node.target.__name__
    elif is_device_query(node):
        name = "device"
    elif node.op in ("call_function", "call_method"):
        method = node.op == "call_method"
        reason = tensor_mutation_reason(node) if method else function_target_reason(node)
        if reason:
            raise UnsupportedGraphError(reason)
        if transpose_view_input(node) is not None:
            name = "transpose_view"
        elif is_dtype_query(node):
            name = "dtype"
        else:
            name = node.target if method else function_name(node.target)
            if name not in (_METHODS if method else FUNCTION_NAMES) and name not in NATIVE_OPERATORS:
                raise UnsupportedGraphError("native operator outside the TileLang capability set")
    else:
        raise UnsupportedGraphError("not an operator call")
    return name, module


def _tensor_operands(node):
    return (arg for arg in node.all_input_nodes if not is_dtype_query(arg))


def _check(call):
    if call.name not in RULES:
        raise UnsupportedGraphError("native operator outside the TileLang capability set")
    require_positional_operands(call.node, call.name)
    for arg in call.node.all_input_nodes:
        if is_dtype_query(arg) and dtype_operand(call.node, call.name) is not arg:
            raise UnsupportedGraphError("operator does not consume a local dtype query")
    reason = call.check_shapes() or RULES[call.name](call)
    if reason:
        raise UnsupportedGraphError(reason)


def check_node(node, submodules, placeholders, validate_inputs, *, inferred=None):
    """Use known constraints even when symbolic_trace supplied no output metadata."""
    try:
        name, module = _resolve(node, submodules)
        if not node.users:
            raise UnsupportedGraphError("unused result retained in original order")
        operands, tensors, options = {}, [], {}
        specs = {}
        for arg in _tensor_operands(node):
            value = example_value(arg, placeholders)
            if isinstance(value, torch.Tensor):
                operands[arg] = PlanningTensor.from_tensor(value, value.device)
                tensors.append(value)
            elif arg in placeholders or "val" in arg.meta or "example_value" in arg.meta:
                # A native option such as a dtype or device may be a graph input.
                options[arg] = value
                continue
            elif inferred is not None and arg in inferred:
                operands[arg] = inferred[arg]
            else:
                specs[arg] = None
                continue
            specs[arg] = operands[arg].spec
        if not specs:
            raise UnsupportedGraphError("missing tensor operands")
        output = planning_output(node, name, placeholders, operands)
        result = TensorSpec.from_tensor(output, output.device) if isinstance(output, torch.Tensor) else None
        call = Call(node, name, module, specs, result)
        amp_dtype = implicit_cast(call, submodules, options)
        if inferred is not None:
            record_result(call, operands, inferred, options, amp_dtype, placeholders)
            output = example_value(node, placeholders)
        if options:
            raise UnsupportedGraphError("non-tensor operand")
        reason = input_reason(node, submodules, placeholders, operands) or gemm_precision_reason(node, placeholders)
        if reason:
            raise UnsupportedGraphError(reason)
        _check(call)
        if amp_dtype is not None:
            raise UnsupportedGraphError(f"{name} requires native Torch autocast to {amp_dtype}")
        if result is None and name != "dtype" and ("example_value" in node.meta or "val" in node.meta):
            raise UnsupportedGraphError("non-tensor result")
        if result is None:
            # Device and grad mode can change before execution. Known storage
            # constraints still apply when there is no example result.
            for tensor in tensors:
                if reason := input_layout_reason(tensor, allow_storage_offset=True, allow_transpose=True):
                    raise UnsupportedGraphError(reason)
        else:
            validate_inputs([*tensors, output], allow_storage_offset=True, allow_transpose=True)
            if reason := output_reason(node, tensors, output):
                raise UnsupportedGraphError(reason)
            if name in BINARY and len(tensors) == 2 and output.dtype != torch.result_type(*tensors):
                raise UnsupportedGraphError("output dtype differs from Torch tensor promotion")
        if len(tensors) != len(specs) or (result is None and name != "dtype"):
            return CapabilityResult(SupportStatus.UNKNOWN, "awaiting concrete partition operands and imported results")
        return CapabilityResult(SupportStatus.SUPPORTED)
    except UnsupportedGraphError as error:
        return CapabilityResult(SupportStatus.UNSUPPORTED, str(error))


def require_supported(node, submodules, env):
    """Rebind using actual partition arguments and just-imported intermediates."""
    from tvm import relax, tirx

    try:
        name, module = _resolve(node, submodules)
        inputs = {}
        for arg in _tensor_operands(node):
            info = getattr(env.get(arg), "struct_info", None)
            if not isinstance(info, relax.TensorStructInfo) or not isinstance(info.shape, relax.ShapeExpr) or not all(
                isinstance(d, tirx.IntImm) for d in info.shape.values
            ):
                raise UnsupportedGraphError(f"cannot establish a static tensor signature for {arg.name}")
            inputs[arg] = TensorSpec(tuple(map(int, info.shape.values)), str(info.dtype))
        _check(Call(node, name, module, inputs))
    except UnsupportedGraphError as error:
        raise UnsupportedGraphError(f"{node.name} ({node.target}): {error}") from error
