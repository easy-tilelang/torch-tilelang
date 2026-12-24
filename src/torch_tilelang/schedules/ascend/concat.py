"""Copy compact inputs into disjoint slices of a concatenated output.

Core ranges can overlap. Each copy reads one source and writes only its
assigned output interval along the concatenation axis.
"""

from __future__ import annotations

from functools import partial
import math

from tvm import tirx, topi

from ...horizontal import balanced_core_ranges
from ...ops.matching import matches_te
from .elementwise import ElementwiseScheduleError, decode_index, make_grouped_simt_kernel, static_shape


def _concat_plan(in_shapes, out_shape):
    """Find the concatenation axis and the destination offset for each input."""
    rank = len(out_shape)
    if any(len(shape) != rank for shape in in_shapes):
        return None
    for axis in range(rank):
        if sum(shape[axis] for shape in in_shapes) != out_shape[axis]:
            continue
        if any(shape[d] != out_shape[d] for shape in in_shapes for d in range(rank) if d != axis):
            continue
        offsets = [0]
        for shape in in_shapes[:-1]:
            offsets.append(offsets[-1] + shape[axis])
        return axis, offsets
    return None


def _copy_widths(shapes, axis, offsets):
    """Keep every vector within one aligned source and destination row."""
    if axis != len(shapes[0]) - 1:
        # A non-final axis moves whole rows with an unchanged inner extent.
        return [math.gcd(4, shapes[0][-1])] * len(shapes)
    # The destination stride matters only when there is another row.
    stride = sum(s[-1] for s in shapes) if math.prod(shapes[0][:-1]) > 1 else 0
    return [math.gcd(4, shape[-1], offset, stride) for shape, offset in zip(shapes, offsets, strict=True)]


def try_schedule_concat(func: tirx.PrimFunc, config=None):
    """Schedule a canonical cat, optionally followed by widening to float32."""
    if len(func.params) < 2 or any(param not in func.buffer_map for param in func.params):
        return None
    *inputs, output = (func.buffer_map[param] for param in func.params)
    try:
        shapes = [static_shape(buffer) for buffer in inputs]
        plan = _concat_plan(shapes, static_shape(output))
    except ElementwiseScheduleError:
        return None
    if plan is None:
        return None
    axis, offsets = plan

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

    if widen or getattr(config, "vector_width", 0) == 1:
        widths = [1] * len(inputs)
    else:
        widths = _copy_widths(shapes, axis, offsets)
    sizes = [math.prod(shape) // width for shape, width in zip(shapes, widths, strict=True)]

    def emit(i, linear):
        width = widths[i]
        src = decode_index(linear * width, shapes[i])
        if width > 1:
            lane = tirx.Var("lane", "int32")
            src[-1] = src[-1] + lane
        dst = list(src)
        dst[axis] = dst[axis] + offsets[i]
        value = tirx.BufferLoad(inputs[i], src)
        if widen:
            value = tirx.Cast(output.dtype, value)
        store = tirx.BufferStore(output, value, dst)
        if width > 1:
            store = tirx.For(lane, 0, width, tirx.ForKind.VECTORIZED, store)
        return store, ()

    # All inputs have the same dtype and threads per tile. The lane count
    # therefore gives the relative volume transferred in one full round.
    allocate = partial(balanced_core_ranges, weights=widths)
    # Unroll scalar copies across rounds without widening an unaligned access.
    unroll = [4 if width == 1 else 1 for width in widths] if not widen else None
    scheduled = make_grouped_simt_kernel(func, config, sizes, emit, allocate=allocate, unroll=unroll)
    if widen:
        scheduled = scheduled.with_attr("tl.graph_schedule", "fused_concat_cast")
    if min(widths) != max(widths):
        scheduled = scheduled.with_attr("tl.graph_vector_widths", widths)
    return scheduled.with_attr("tl.graph_vector_width", min(widths))
