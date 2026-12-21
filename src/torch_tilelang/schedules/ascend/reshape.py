"""Ascend graph schedule for a static reshape (flat identity copy).

A reshape between two row-major contiguous tensors keeps element order, so the
kernel is a flat copy: ``out[decode(i, out_shape)] = in[decode(i, in_shape)]``.
This lets ``view``/``reshape`` stay inside a partition instead of acting as a
native boundary.
"""

from __future__ import annotations

import math

from tvm import tirx, topi

from ...ops.matching import matches_te
from .elementwise import ElementwiseScheduleError, decode_index, make_tiled_simt_kernel, static_shape


def try_schedule_reshape(func: tirx.PrimFunc, config=None):
    if len(func.params) != 2 or any(param not in func.buffer_map for param in func.params):
        return None
    source, output = (func.buffer_map[param] for param in func.params)
    try:
        in_shape, out_shape = static_shape(source), static_shape(output)
    except ElementwiseScheduleError:
        return None
    if source.dtype != output.dtype or math.prod(in_shape) != math.prod(out_shape):
        return None
    if not matches_te(func, lambda x: topi.reshape(x, output.shape)):
        return None

    def emit(linear):
        value = tirx.BufferLoad(source, decode_index(linear, in_shape))
        return tirx.BufferStore(output, value, decode_index(linear, out_shape)), ()

    scheduled = make_tiled_simt_kernel(func, config, math.prod(out_shape), emit, prefix="rs")

    from .operators import _finish

    return _finish(scheduled, func, "reshape")
