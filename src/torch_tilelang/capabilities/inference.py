"""Infer FX planning facts without executing the graph or touching tensor data."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import fx
from torch._subclasses.fake_tensor import FakeTensor

from ..errors import UnsupportedGraphError
from ..fx_embedding_bag import BAG_NAMES, embedding_bag_args
from ..fx_ops import (
    ATEN_CASTS, CAST_METHODS, NATIVE_CAST_METHODS, NPU_CONTIGUOUS_RESULTS, autocast_dtype, cast_args,
    example_value, is_plain_tensor, npu_autocast_policy, softmax_args, transpose_view_input,
)
from ..layout import is_dense_transpose
from ..ops.matching import FLOAT_DTYPES
from .core import Call, TensorSpec
from .views import is_dtype_query


# These pure calls convey facts through native boundaries. Their storage
# semantics are left to Torch and do not add any new lowering rules.
NATIVE_OPERATORS = {
    "sin", "cos", "tanh", "neg", "clone", "detach", "contiguous",
    *NATIVE_CAST_METHODS,
    "view", "reshape", "flatten", "select", "narrow", "permute", "transpose",
    "squeeze", "unsqueeze", "expand", "expand_as", "broadcast_to", "as_strided", "diagonal", "unfold",
}
NATIVE_OVERLOADS = {
    *ATEN_CASTS, torch.ops.aten.clone.default, torch.ops.aten.detach.default, torch.ops.aten.contiguous.default,
    torch.ops.aten.slice.Tensor, torch.ops.aten.select.int, torch.ops.aten.narrow.default, torch.ops.aten.permute.default,
    torch.ops.aten.expand.default, torch.ops.aten.unsqueeze.default, torch.ops.aten.squeeze.dim, torch.ops.aten.squeeze.default,
    torch.ops.aten.view.default, torch.ops.aten.reshape.default, torch.ops.aten.as_strided.default,
}


class PlanningTensor(NamedTuple):
    """A concrete operand or a temporary Meta result and its originating device."""

    value: torch.Tensor
    device: torch.device | None
    spec: TensorSpec

    @classmethod
    def from_tensor(cls, value, device):
        return cls(value, device, TensorSpec.from_tensor(value))

    def meta(self):
        value = self.value
        if value.layout != torch.strided or any(type(s) is not int for s in (*value.stride(), value.storage_offset())):
            raise ValueError("unknown strided layout")
        # empty_strided alone would reset the offset of an existing slice.
        base = torch.empty(0, dtype=value.dtype, device="meta")
        result = base.as_strided(value.shape, value.stride(), value.storage_offset())
        return torch._neg_view(result) if value.is_neg() else result


def _is_cast(node):
    return (node.op == "call_method" and node.target in (CAST_METHODS | NATIVE_CAST_METHODS)
            or node.op == "call_function" and node.target in ATEN_CASTS)


def _dtype_only(args, options):
    target = options.get(args.target, args.target)
    return options.get(args.device, args.device) is None and (
        isinstance(target, torch.dtype) or isinstance(target, fx.Node) and is_dtype_query(target)
    )


def discard_unreliable_cast_metadata(gm):
    """Drop only dependent FP64 tracing hints on the backend's private graph copy."""
    uncertain = set()
    for node in gm.graph.nodes:
        value = example_value(node, {})
        if not isinstance(value, FakeTensor) or value.device.type != "npu" or value.dtype != torch.float64:
            continue
        # A dtype-only NPU conversion can actually return FP32. A fake FP64
        # consumer would otherwise veto both planning and import before rebinding.
        if uncertain.isdisjoint(node.all_input_nodes):
            try:
                if not _is_cast(node) or not _dtype_only(cast_args(node), {}):
                    continue
            except UnsupportedGraphError:
                continue
        uncertain.add(node)
        node.meta.pop("example_value", None)
        node.meta.pop("val", None)


def planning_output(node, name, placeholders, operands):
    """Resolve trusted device queries and device-specific layouts before admission."""
    value = example_value(node, placeholders)
    if name == "device":
        owner = operands.get(node.args[0])
        if owner is not None and owner.device is not None and is_plain_tensor(owner.value):
            value = placeholders[node] = owner.device
    elif name == "transpose_view":
        matrix = example_value(transpose_view_input(node), placeholders)
        if is_plain_tensor(matrix) and matrix.layout == torch.strided and matrix.ndim == 2:
            value = placeholders[node] = matrix.t()
    elif (name in NPU_CONTIGUOUS_RESULTS and isinstance(value, FakeTensor)
          and value.device.type == "npu" and is_dense_transpose(value)):
        with torch._C.DisableTorchFunction(), torch._C._DisableTorchDispatch():
            dense = torch.empty(value.shape, dtype=value.dtype, device="meta", requires_grad=value.requires_grad)
            value = placeholders[node] = FakeTensor(value.fake_mode, dense, value.device)
    return value


def implicit_cast(call, submodules, operands, options):
    """Return the dtype Torch must implicitly cast to, if the inputs require it."""
    floats = [arg for arg in operands.values() if arg.spec.dtype in FLOAT_DTYPES]
    if not floats or not all(arg.device is not None and arg.device.type == "npu" for arg in floats):
        return None
    policy = npu_autocast_policy(call.node, submodules, options=options)
    if policy is None:
        return None
    # Dynamo records the dtype inside each nested autocast context. The
    # ambient mode at backend entry applies only when no result was traced.
    if call.output is not None:
        dtype = getattr(torch, call.output.dtype)
    else:
        amp = autocast_dtype(floats[0].device)
        if amp is None:
            return None
        dtype = amp if policy == "lower_precision_fp" else torch.float32
    return dtype if any(getattr(torch, arg.spec.dtype) != dtype for arg in floats) else None


def _conversion(call, operands, inferred, options):
    args = cast_args(call.node, options=options)
    source = operands.get(args.input)
    if source is None:
        return None
    device = source.device
    target = options.get(args.target, args.target)
    if isinstance(target, fx.Node):
        if other := operands.get(target):
            target, device = other.value.dtype, other.device
        else:
            target = inferred.get(target)
            if not isinstance(target, torch.dtype):
                return None
    requested = options.get(args.device, args.device)
    if requested is not None:
        device = torch.device(requested) if type(requested) in (torch.device, str) else None
    # An unknown device or an unspecified index does not prove that a copy
    # occurs. Preserve the source layout until a transfer is certain.
    transfer = device is not None and source.device is not None and (
        device.type != source.device.type or device.index is not None and source.device.index is not None and device != source.device
    )
    copy = options.get(args.copy, args.copy)
    memory_format = options.get(args.memory_format, args.memory_format)
    if type(copy) is not bool or (memory_format is not None and not isinstance(memory_format, torch.memory_format)):
        return None
    # Model the supported specialization of dtype-only NPU casts. Even an
    # FP32 input gets fresh storage. The cast stays native and real FP64
    # arguments are still rejected on import, including on a cache miss.
    if (target == torch.float64 and device is not None and device.type == "npu"
            and source.value.dtype != torch.float64 and _dtype_only(args, options)):
        target, copy = torch.float32, True
    result = source.meta().to(dtype=target, copy=copy or transfer, memory_format=memory_format)
    return PlanningTensor.from_tensor(result, device)


def _bag_result(call):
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
    if rows >= 0:
        return torch.empty((rows, weight.shape[1]), device="meta", dtype=getattr(torch, weight.dtype))
    return None


def _meta_result(call, operands, inferred, options, amp_dtype):
    node = call.node

    def substitute(value):
        if isinstance(value, fx.Node):
            if value in options:
                value = options[value]
            elif isinstance(dtype := inferred.get(value), torch.dtype):
                return dtype
            elif value in operands:
                tensor = operands[value].meta()
                return tensor.to(amp_dtype) if amp_dtype is not None and tensor.is_floating_point() else tensor
        if value is Ellipsis or type(value) in (int, float, bool, str, torch.dtype, torch.memory_format, type(None)):
            return value
        raise ValueError("unknown operand for Meta inference")

    if call.name == "softmax":
        # The result is fresh and contiguous. Avoid implicit-dimension warnings.
        bound = softmax_args(node, call.module)
        x = substitute(bound.input)
        return torch.empty(x.shape, device="meta", dtype=substitute(bound.dtype) or x.dtype)
    if call.name in BAG_NAMES:
        return _bag_result(call)
    if call.module is not None:
        # Never call a user's forward or hooks.
        x = substitute(node.args[0] if node.args else node.kwargs["input"])
        return torch.relu(x) if call.name == "relu" else torch.nn.functional.gelu(x)

    args, kwargs = fx.node.map_aggregate((node.args, node.kwargs), substitute)
    if node.op == "call_method":
        if not args or not isinstance(args[0], torch.Tensor):
            return None
        return getattr(args[0], node.target)(*args[1:], **kwargs)
    return node.target(*args, **kwargs)


def _infer_tensor(call, operands, inferred, options, amp_dtype):
    if _is_cast(call.node):
        return _conversion(call, operands, inferred, options)
    first = next(iter(operands.values()))
    device = next((t.device for t in operands.values() if t.value.is_floating_point()), first.device)
    result = _meta_result(call, operands, inferred, options, amp_dtype)
    if not isinstance(result, torch.Tensor) or result.device.type != "meta":
        return None
    if device is not None and device.type == "npu" and call.name in NPU_CONTIGUOUS_RESULTS:
        # NPU allocates dense rows even where Meta preserves a transpose.
        result = result.contiguous()
    return PlanningTensor.from_tensor(result, device)


def record_result(call: Call, operands, inferred, options, amp_dtype, placeholders):
    """Keep planning facts only for consumers, independently of operator admission."""
    node = call.node
    if not operands or not all(is_plain_tensor(t.value) for t in operands.values()):
        return
    if node.op == "call_method" and any(node.target in vars(t.value) for t in operands.values()):
        return
    if call.name == "dtype":
        if spec := call.inputs.get(node.args[0]):
            inferred[node] = getattr(torch, spec.dtype)
        return
    traced = example_value(node, placeholders)
    if traced is not None or "val" in node.meta or "example_value" in node.meta:
        # A view or preserve-format copy inherits its input's *actual* strides.
        # Replay only the affected chain and keep traced dtype/shape authoritative.
        if (not isinstance(traced, FakeTensor) or traced.device.type != "npu" or node in placeholders
                or not any(arg.op.startswith("call_") and arg in placeholders for arg in operands)):
            return
    elif not any(user.op.startswith("call_") for user in node.users):
        return
    try:
        # Planning on temporary Meta tensors must not invoke user dispatch modes.
        with torch._C.DisableTorchFunction(), torch._C._DisableTorchDispatch(), torch.no_grad():
            result = _infer_tensor(call, operands, inferred, options, amp_dtype)
            if result is None:
                return
            if traced is None:
                inferred[node] = result
            elif (result.spec == call.output and result.device == traced.device
                    and (result.value.stride() != traced.stride() or result.value.storage_offset() != traced.storage_offset())):
                layout = result.value.requires_grad_(traced.requires_grad)
                placeholders[node] = FakeTensor(traced.fake_mode, layout, traced.device)
    except (RuntimeError, TypeError, ValueError, IndexError, OverflowError):
        # Missing Meta support or invalid operands leave the result unknown.
        # Admission and real compilation run outside this exception handler.
        pass
