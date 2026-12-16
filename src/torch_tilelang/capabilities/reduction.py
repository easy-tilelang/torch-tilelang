"""Reduction axes supported by the Ascend baseline schedules."""

import math

import torch

from ..fx_ops import reduction_args, softmax_args
from ..ops.matching import FLOAT_DTYPES
from .core import Call


def reduction(call: Call):
    if reason := call.check_floating():
        return reason
    if call.name == "softmax":
        if len(call.node.args) > 2:
            return "native softmax with additional positional arguments"
        args = softmax_args(call.node, call.module)
    else:
        args = reduction_args(call.node)
    if isinstance(args.dtype, torch.dtype) and str(args.dtype).removeprefix("torch.") not in FLOAT_DTYPES:
        return f"{call.name} requires a supported floating point output dtype"
    dim = args.dim
    if isinstance(dim, (tuple, list)) and len(dim) == 1:
        dim = dim[0]
    if dim is not None and type(dim) is not int:
        return "expected a single static reduction axis"
    x = call.inputs.get(args.input)
    if x is None:
        return None
    if dim is None and x.ndim == 1 and call.name != "softmax":
        dim = 0
    penultimate = x.ndim == 3 or (x.ndim > 3 and call.name == "sum")
    if x.ndim == 0 or dim is None or not (
        dim in (-1, x.ndim - 1) or (penultimate and dim in (-2, x.ndim - 2))
    ):
        return "expected the final axis, a rank-3 middle axis, or a higher-rank floating sum on the penultimate axis"
    if call.name == "mean" and x.ndim == 1 and not args.keepdim:
        return "mean with a scalar output requires native Torch"
    if math.prod(x.shape) > 2**31 - 1:
        return "reduction input exceeds the signed 32-bit element limit"
    return None
