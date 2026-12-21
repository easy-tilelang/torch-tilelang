"""Ascend graph schedule for concatenation along one axis.

The FX importer lowers ``torch.cat`` to a single output block whose elements
select among several inputs along one axis.  That block is not injective in the
elementwise sense (multiple inputs, piecewise select, and index expressions the
elementwise validator cannot bound-prove), so it needs its own family.

We rebuild an equivalent scalar expression with *clamped* input reads so every
load stays inside its buffer regardless of which branch is taken, then reuse the
shared scalar SIMT launch template.
"""

from __future__ import annotations

import math

from tvm import tirx, topi

from ...ops.matching import matches_te
from .elementwise import ElementwiseScheduleError, decode_index, make_tiled_simt_kernel, static_shape


def _concat_plan(inputs, out_shape):
    """Find the concatenation axis and each input's offset and length."""
    in_shapes = [static_shape(buffer) for buffer in inputs]
    rank = len(out_shape)
    if any(len(shape) != rank for shape in in_shapes):
        return None
    for axis in range(rank):
        if sum(shape[axis] for shape in in_shapes) != out_shape[axis]:
            continue
        if any(shape[d] != out_shape[d] for shape in in_shapes for d in range(rank) if d != axis):
            continue
        offset = 0
        parts = []
        for buffer, shape in zip(inputs, in_shapes):
            length = shape[axis]
            parts.append((buffer, offset, length))
            offset += length
        return axis, parts
    return None


def _clamp(value, low, high):
    low = tirx.IntImm(value.dtype, low)
    high = tirx.IntImm(value.dtype, high)
    return tirx.Select(value < low, low, tirx.Select(value > high, high, value))


def try_schedule_concat(func: tirx.PrimFunc, config=None):
    """Schedule a canonical cat, optionally followed by widening to float32."""
    if len(func.params) < 2 or any(param not in func.buffer_map for param in func.params):
        return None
    *inputs, output = (func.buffer_map[param] for param in func.params)
    try:
        out_shape = static_shape(output)
        plan = _concat_plan(inputs, out_shape)
    except ElementwiseScheduleError:
        return None
    if plan is None:
        return None
    axis, parts = plan

    source_dtype = inputs[0].dtype
    if any(b.dtype != source_dtype for b in inputs):
        return None
    widen = source_dtype != output.dtype
    if widen and output.dtype != "float32":
        return None

    def reference(*xs):
        joined = topi.concatenate(xs, axis)
        return topi.cast(joined, output.dtype) if widen else joined

    if not matches_te(func, reference):
        return None

    def emit(linear):
        coords = decode_index(linear, out_shape)
        index = coords[axis]
        expression = None
        for buffer, offset, length in reversed(parts):
            # Clamp even unselected loads so every read stays in bounds.
            src = list(coords)
            src[axis] = _clamp(index - tirx.IntImm("int64", offset), 0, length - 1)
            value = tirx.BufferLoad(buffer, src)
            if expression is None:
                expression = value
            else:
                in_range = tirx.And(index >= tirx.IntImm("int64", offset), index < tirx.IntImm("int64", offset + length))
                expression = tirx.Select(in_range, value, expression)
        if widen:
            expression = tirx.Cast(output.dtype, expression)
        return tirx.BufferStore(output, expression, coords), ()

    scheduled = make_tiled_simt_kernel(func, config, math.prod(out_shape), emit, prefix="concat")
    if widen:
        scheduled = scheduled.with_attr("tl.graph_schedule", "fused_concat_cast")
    return scheduled.with_attr("tl.graph_vector_width", 1)
