"""Resolve trusted FX calls once and apply the same families before Relax emission."""

from __future__ import annotations

import torch

from ..errors import UnsupportedGraphError
from ..fx_embedding_bag import BAG_NAMES, BAG_SUM_TARGETS
from ..fx_ops import (
    FUNCTION_NAMES, GEMM_NAMES, example_value, function_name, gemm_precision_reason, is_plain_module,
    native_function_reason, tensor_effect_reason, transpose_view_input,
)
from ..layout import input_layout_reason
from .common import input_reason, output_reason
from .concat import concat
from .core import Call, CapabilityResult, SupportStatus, TensorSpec
from .elementwise import BINARY, activation, arithmetic
from .indexing import embedding_bag, paired_index
from .inference import NATIVE_UNARY, record_result
from .matrix import addmm, linear, matmul
from .normalization import rms_norm
from .reduction import reduction
from .views import CAST_METHODS, cast, dtype_operand, dtype_query, is_dtype_query, view


REDUCTIONS = {"sum", "mean", "amax", "softmax"}
MODULES = {torch.nn.ReLU: "relu", torch.nn.Softmax: "softmax", torch.nn.GELU: "gelu"}
_METHODS = {name for name in FUNCTION_NAMES if hasattr(torch.Tensor, name)} | CAST_METHODS | {"__pow__"}
RULES = {
    **dict.fromkeys(BINARY, arithmetic),
    **dict.fromkeys(("relu", "silu", "gelu", "sigmoid", "sqrt", "rsqrt", "exp", "square", "pow", "__pow__"), activation),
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
    """Never dispatch a custom operator by its unqualified name."""
    module = None
    if node.op == "call_module":
        module = submodules[node.target]
        if not is_plain_module(module, *MODULES) or getattr(module, "inplace", False):
            raise UnsupportedGraphError("native opaque or in-place module")
        name = MODULES[type(module)]
    elif node.op in ("call_function", "call_method"):
        method = node.op == "call_method"
        reason = tensor_effect_reason(node) if method else native_function_reason(node)
        if reason:
            raise UnsupportedGraphError(reason)
        if transpose_view_input(node) is not None:
            name = "transpose_view"
        elif is_dtype_query(node):
            name = "dtype"
        else:
            name = node.target if method else function_name(node.target)
            if name not in (_METHODS if method else FUNCTION_NAMES) and name not in NATIVE_UNARY:
                raise UnsupportedGraphError("native operator outside the TileLang capability set")
    else:
        raise UnsupportedGraphError("not an operator call")
    if (not node.args and node.target not in BAG_SUM_TARGETS
            and name not in REDUCTIONS | GEMM_NAMES | {"silu", "gelu", "rms_norm", "addmm", "linear", "cat", "transpose_view"}):
        raise UnsupportedGraphError("TileLang requires tensor operands passed positionally")
    return name, module


def _operands(node, name):
    for arg in node.all_input_nodes:
        if not is_dtype_query(arg):
            yield arg
        elif dtype_operand(node, name) is not arg:
            raise UnsupportedGraphError("operator does not consume a local dtype query")


def _check(call):
    if call.name not in RULES:
        raise UnsupportedGraphError("native operator outside the TileLang capability set")
    reason = call.check_shapes() or RULES[call.name](call)
    if reason:
        raise UnsupportedGraphError(reason)


def check_node(node, submodules, placeholders, validate_inputs, *, inferred=None):
    """Use known constraints even when symbolic_trace supplied no output metadata."""
    try:
        name, module = _resolve(node, submodules)
        if not node.users:
            raise UnsupportedGraphError("unused result retained in original order")
        reason = input_reason(node, submodules, placeholders) or gemm_precision_reason(node, placeholders)
        if reason:
            raise UnsupportedGraphError(reason)
        specs, tensors = {}, []
        for arg in _operands(node, name):
            value = example_value(arg, placeholders)
            if isinstance(value, torch.Tensor):
                specs[arg] = TensorSpec.from_tensor(value)
                tensors.append(value)
            elif arg in placeholders or "val" in arg.meta or "example_value" in arg.meta:
                raise UnsupportedGraphError("non-tensor operand")
            else:
                specs[arg] = inferred.get(arg) if inferred is not None else None
        if not specs:
            raise UnsupportedGraphError("missing tensor operands")
        output = example_value(node, placeholders)
        result = TensorSpec.from_tensor(output) if isinstance(output, torch.Tensor) else None
        call = Call(node, name, module, specs, result)
        if inferred is not None:
            record_result(call, tensors, inferred)
        _check(call)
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
        for arg in _operands(node, name):
            info = getattr(env.get(arg), "struct_info", None)
            if not isinstance(info, relax.TensorStructInfo) or not isinstance(info.shape, relax.ShapeExpr) or not all(
                isinstance(d, tirx.IntImm) for d in info.shape.values
            ):
                raise UnsupportedGraphError(f"cannot establish a static tensor signature for {arg.name}")
            inputs[arg] = TensorSpec(tuple(map(int, info.shape.values)), str(info.dtype))
        _check(Call(node, name, module, inputs))
    except UnsupportedGraphError as error:
        raise UnsupportedGraphError(f"{node.name} ({node.target}): {error}") from error
