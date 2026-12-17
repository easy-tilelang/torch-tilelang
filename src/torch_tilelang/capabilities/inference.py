"""Infer logical signatures for FX planning without running the user's graph."""

import torch
from torch import fx

from ..fx_embedding_bag import BAG_NAMES, EmbeddingBagSpec
from ..fx_ops import is_plain_tensor
from .core import Call, TensorSpec
from .views import dtype_operand


# These pure operations can convey shape and dtype through a native boundary.
# They have no TileLang lowering and are never admitted to a partition.
NATIVE_UNARY = {"sin", "cos", "tanh", "neg"}


def _meta_result(call, inferred):
    def substitute(value):
        if isinstance(value, fx.Node):
            if isinstance(dtype := inferred.get(value), torch.dtype):
                return dtype
            spec = call.inputs.get(value)
            if spec is not None:
                return torch.empty(spec.shape, dtype=getattr(torch, spec.dtype), device="meta")
        elif type(value) in (int, float, bool, str, torch.dtype, torch.memory_format, type(None)):
            return value
        raise ValueError("unknown operand for Meta inference")

    node = call.node
    if call.module is not None:
        # All registered modules preserve shape and dtype. Never run forward or hooks.
        return substitute(node.args[0] if node.args else node.kwargs.get("input"))
    if call.name == "softmax":
        # The axis cannot affect the signature. Calling F.softmax with implicit
        # dim would also emit a user warning during planning.
        dtype = substitute(dtype_operand(node, call.name))
        spec = call.first()
        if spec is None or (dtype is not None and not isinstance(dtype, torch.dtype)):
            return None
        return torch.empty(spec.shape, dtype=dtype or getattr(torch, spec.dtype), device="meta")
    if call.name in BAG_NAMES:
        bag = EmbeddingBagSpec.bind(node)
        offsets, weight = substitute(bag.offsets), substitute(bag.weight)
        return weight.new_empty((offsets.shape[0] - int(bag.include_last_offset), weight.shape[1]))

    args, kwargs = fx.node.map_aggregate((node.args, node.kwargs), substitute)
    if node.op == "call_method":
        if not args or not isinstance(args[0], torch.Tensor):
            return None
        if call.name == "to":
            # Do not let a device overload attempt to copy out of Meta.
            if len(args) > 2 or "device" in kwargs or (len(args) == 2 and not isinstance(args[1], (torch.dtype, torch.Tensor))):
                return None
        return getattr(args[0], node.target)(*args[1:], **kwargs)
    return node.target(*args, **kwargs)


def record_result(call: Call, tensors, inferred):
    """Keep logical facts only for consumers, independently of operator admission."""
    node = call.node
    if not any(user.op.startswith("call_") for user in node.users) or not all(is_plain_tensor(t) for t in tensors):
        return
    if call.name == "dtype":
        if spec := call.first():
            inferred[node] = getattr(torch, spec.dtype)
        return
    if call.output is not None or "val" in node.meta or "example_value" in node.meta:
        return
    try:
        # Planning on temporary Meta tensors must not invoke user dispatch modes.
        with torch._C.DisableTorchFunction(), torch._C._DisableTorchDispatch(), torch.no_grad():
            result = _meta_result(call, inferred)
            if isinstance(result, torch.Tensor) and result.device.type == "meta":
                inferred[node] = TensorSpec.from_tensor(result)
    except (RuntimeError, TypeError, ValueError, IndexError, OverflowError):
        # Missing Meta support or invalid operands leave the result unknown.
        # Admission and real compilation run outside this exception handler.
        pass
