"""Infer metadata after common native calls. Only known builtins may run on Meta."""

import operator

import torch
from torch import fx
from torch.fx.node import map_aggregate
from torch.nn import functional as F

from ..errors import UnsupportedGraphError
from ..ir import Value
from .rules import UNKNOWN

aten = torch.ops.aten
_METHODS = {
    name: getattr(torch.Tensor, name)
    for name in (
        "abs",
        "sin",
        "cos",
        "clone",
        "detach",
        "contiguous",
        "narrow",
        "flatten",
        "split",
        "chunk",
        "unbind",
        "expand",
        "permute",
        "transpose",
        "bmm",
        "to",
        "long",
        "int",
        "float",
        "half",
        "bfloat16",
        "double",
        "sum",
        "mean",
        "amax",
        "softmax",
    )
}
_FUNCTIONS = (
    torch.sin,
    torch.cos,
    torch.abs,
    torch.clone,
    torch.permute,
    torch.transpose,
    torch.bmm,
    torch.add,
    torch.addmm,
    torch.sum,
    torch.mean,
    torch.amax,
    torch.softmax,
    F.softmax,
    F.gelu,
    F.linear,
    torch.flatten,
    torch.split,
    torch.chunk,
    torch.unbind,
    torch.cat,
    torch.concat,
    torch.concatenate,
    aten._to_copy.default,
    aten.to.dtype,
    aten.clone.default,
    aten.flatten.using_ints,
    aten.split.Tensor,
    aten.split_with_sizes.default,
    aten.unbind.int,
    aten.permute.default,
    aten.transpose.int,
    aten.bmm.default,
    aten.slice.Tensor,
    operator.getitem,
    F.rms_norm,
    F.embedding_bag,
)


class NativeFacts:
    def __init__(self, state):
        self.state = state
        self.nodes = {}
        self.devices = {}

    def operand(self, x):
        if isinstance(x, fx.Node):
            value = self.state.values[x]
            if x in self.nodes:
                raw = self.nodes[x]
                if type(raw) in (torch.Tensor, torch.nn.Parameter) and (raw.device.type != "meta" or type(raw) is torch.nn.Parameter):
                    raw = torch.empty_strided(raw.shape, raw.stride(), dtype=raw.dtype, device="meta").as_strided(
                        raw.shape, raw.stride(), raw.storage_offset()
                    )
                return raw
            if isinstance(value, Value):
                t = torch.empty(value.spec.physical, device="meta", dtype=value.spec.torch_dtype)
                return t.t() if value.spec.transpose else t
            x = value
        if x is None or x is Ellipsis or type(x) in (bool, int, float, str, torch.dtype, torch.device, torch.memory_format):
            return x
        raise TypeError("no native operand metadata")

    def observe(self, node, x):
        if (
            type(x) in (torch.Tensor, torch.nn.Parameter)
            and not any(hasattr(torch.Tensor, k) for k in vars(x))
            and x.layout == torch.strided
            and all(type(d) is int for d in x.shape)
        ):
            self.nodes[node] = x
            self.devices[node] = x.device
        elif x is None or type(x) in (bool, int, float, str, torch.dtype, torch.device):
            self.nodes[node] = x

    def infer(self, node):
        target = node.target
        if node.op == "call_method" and target in _METHODS:
            target = _METHODS[target]
        elif node.op != "call_function" or not any(target is f for f in _FUNCTIONS):
            if target is getattr and node.args[1:] == ("device",):
                return self.devices.get(node.args[0]) or UNKNOWN
            return UNKNOWN
        try:
            args, kwargs = map_aggregate((node.args, node.kwargs), self.operand)
            kwargs = dict(kwargs)
            if "out" in kwargs:
                return UNKNOWN
            explicit_device = False
            if target is _METHODS["to"] or target is aten._to_copy.default:
                # Device transfers must not materialize a real tensor while planning.
                opts = list(args)
                if "device" in kwargs or (len(args) > 1 and isinstance(args[1], (str, torch.device))):
                    explicit_device = True
                    device = torch.device(kwargs.pop("device") if "device" in kwargs else opts.pop(1))
                    if target is _METHODS["to"]:
                        kwargs["copy"] = kwargs.get("copy", False) or device != self.devices.get(node.args[0])
                    self.devices[node] = device
                args = tuple(opts)
            if target is F.embedding_bag:
                i, w = args[:2]
                offsets = args[2] if len(args) > 2 else kwargs.get("offsets")
                height = i.shape[0] if i.ndim == 2 else offsets.numel() - kwargs.get("include_last_offset", False)
                result = w.new_empty((height, w.shape[1]))
            else:
                result = target(*args, **kwargs)
            # Keep each native view's stride and offset for a later getitem.
            # A tuple of views is not itself a compilable tensor.
            if isinstance(result, (tuple, list)) and all(type(v) is torch.Tensor and v.device.type == "meta" for v in result):
                self.nodes[node] = result
            if type(result) is torch.Tensor and result.device.type == "meta":
                device = self.devices.get(node)
                if device is not None and device.type == "npu":
                    result = self._npu_result(node, result, explicit_device, kwargs)
                self.nodes[node] = result
                return self.state.bind_input(node, result)
        except UnsupportedGraphError:
            return None
        except (TypeError, ValueError, RuntimeError, IndexError, AttributeError):
            pass
        return UNKNOWN

    def _npu_result(self, node, result, explicit_device, kwargs):
        """Model differences between the native NPU operator and its Meta implementation."""
        op = self.state.ops.get(node)
        if node.target in (torch.sin, torch.cos, "sin", "cos"):
            result = result.contiguous()
        elif (
            not explicit_device and result.dtype == torch.float64 and node.target in ("to", "double", aten.to.dtype, aten._to_copy.default)
        ):
            result = result.float()
        dtype = self.state.autocast_dtype("npu")
        if dtype is not None:
            if op in ("linear", "mm", "bmm", "matmul", "addmm"):
                result = result.to(dtype)
            elif op in ("sum", "softmax") and kwargs.get("dtype") is None:
                result = result.float()
        return result
