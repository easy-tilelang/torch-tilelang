"""Infer logical signatures for FX planning without running the user's graph."""

import torch
from torch import fx

from ..fx_embedding_bag import BAG_NAMES, embedding_bag_args
from ..fx_ops import ATEN_CASTS, CAST_METHODS, cast_args, is_plain_tensor, softmax_args
from .core import Call, TensorSpec


# These pure operations can convey shape and dtype through a native boundary.
# They have no TileLang lowering and are never admitted to a partition.
NATIVE_UNARY = {
    "sin", "cos", "tanh", "neg", "clone", "detach", "contiguous",
    "bool", "byte", "char", "short", "int", "long", "double",
}
NATIVE_OVERLOADS = {
    *ATEN_CASTS, torch.ops.aten.clone.default, torch.ops.aten.detach.default, torch.ops.aten.contiguous.default,
}


def _conversion_spec(call, inferred, options):
    """Only the input shape and requested dtype affect this signature."""
    if call.name == "softmax":
        # Avoid emitting the functional implicit-dim warning during planning.
        args = softmax_args(call.node)
        target = args.dtype
    else:
        # No device, copy or layout option should ever be executed here.
        args = cast_args(call.node, options=options)
        target = args.target
    source = call.inputs.get(args.input)
    if isinstance(target, fx.Node):
        target = options.get(target, target)
    if source is None or target is None:
        return source
    if isinstance(target, fx.Node):
        other = call.inputs.get(target)
        if other is not None and call.name != "softmax":
            return TensorSpec(source.shape, other.dtype)
        target = inferred.get(target)
    if isinstance(target, torch.dtype):
        return TensorSpec(source.shape, str(target).removeprefix("torch."))
    return None


def _bag_spec(call):
    args = embedding_bag_args(call.node)
    weight = call.inputs.get(args["weight"])
    # max_norm can update the table. Never execute the operation to infer its shape.
    if weight is None or weight.ndim != 2 or args.get("max_norm") is not None or type(args["include_last_offset"]) is not bool:
        return None
    if args["offsets"] is None:
        indices = call.inputs.get(args["indices"])
        if indices is None or indices.ndim != 2:
            return None
        rows = indices.shape[0]
    else:
        offsets = call.inputs.get(args["offsets"])
        if offsets is None or offsets.ndim != 1:
            return None
        rows = offsets.shape[0] - int(args["include_last_offset"])
    return TensorSpec((rows, weight.shape[1]), weight.dtype) if rows >= 0 else None


def _infer_spec(call, inferred, options):
    node = call.node
    if call.module is not None:
        # All registered modules preserve shape and dtype. Never run forward or hooks.
        return call.inputs.get(node.args[0] if node.args else node.kwargs.get("input"))
    if call.name in CAST_METHODS or node.target in ATEN_CASTS or call.name == "softmax":
        return _conversion_spec(call, inferred, options)
    if call.name in BAG_NAMES:
        return _bag_spec(call)

    def substitute(value):
        if isinstance(value, fx.Node):
            if value in options:
                value = options[value]
            elif isinstance(dtype := inferred.get(value), torch.dtype):
                return dtype
            elif (spec := call.inputs.get(value)) is not None:
                return torch.empty(spec.shape, dtype=getattr(torch, spec.dtype), device="meta")
        if type(value) in (int, float, bool, str, torch.dtype, torch.memory_format, type(None)):
            return value
        raise ValueError("unknown operand for Meta inference")

    args, kwargs = fx.node.map_aggregate((node.args, node.kwargs), substitute)
    if node.op == "call_method":
        if not args or not isinstance(args[0], torch.Tensor):
            return None
        result = getattr(args[0], node.target)(*args[1:], **kwargs)
    else:
        result = node.target(*args, **kwargs)
    if isinstance(result, torch.Tensor) and result.device.type == "meta":
        return TensorSpec.from_tensor(result)
    return None


def record_result(call: Call, tensors, inferred, options):
    """Keep logical facts only for consumers, independently of operator admission."""
    node = call.node
    if not any(user.op.startswith("call_") for user in node.users) or not all(is_plain_tensor(t) for t in tensors):
        return
    if node.op == "call_method" and any(node.target in vars(t) for t in tensors):
        return
    if call.name == "dtype":
        if spec := call.inputs.get(node.args[0]):
            inferred[node] = getattr(torch, spec.dtype)
        return
    if call.output is not None or "val" in node.meta or "example_value" in node.meta:
        return
    try:
        # Planning on temporary Meta tensors must not invoke user dispatch modes.
        with torch._C.DisableTorchFunction(), torch._C._DisableTorchDispatch(), torch.no_grad():
            if (spec := _infer_spec(call, inferred, options)) is not None:
                inferred[node] = spec
    except (RuntimeError, TypeError, ValueError, IndexError, OverflowError):
        # Missing Meta support or invalid operands leave the result unknown.
        # Admission and real compilation run outside this exception handler.
        pass
