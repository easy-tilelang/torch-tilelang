"""Last-axis normalization contracts."""

from ..fx_ops import rms_norm_args, rms_norm_argument_reason
from .core import Call


def rms_norm(call: Call):
    try:
        arg, shape, weight, eps = rms_norm_args(call.node)
    except TypeError as error:
        return f"invalid RMSNorm arguments: {error}"
    x = call.inputs.get(arg)
    if reason := rms_norm_argument_reason(shape, eps, x.shape if x else None):
        return reason
    w = call.inputs.get(weight)
    if w is not None and w.shape != tuple(shape):
        return "RMSNorm weight shape must match normalized_shape"
    return call.check_floating()
