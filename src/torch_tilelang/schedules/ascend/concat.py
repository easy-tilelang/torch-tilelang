"""Copy compact inputs into disjoint slices of a concatenated output.

Core ranges can overlap. Each copy reads one source and writes only its
assigned output interval along the concatenation axis.
"""

from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class ConcatLayout:
    """The same destination mapping applies to copies and direct producers."""

    inputs: list[tirx.Buffer]
    output: tirx.Buffer
    shapes: list[tuple[int, ...]]
    axis: int
    offsets: list[int]

    @property
    def widen(self):
        return self.inputs[0].dtype != self.output.dtype

    def widths(self, config):
        if self.widen or getattr(config, "vector_width", 0) == 1:
            return [1] * len(self.inputs)
        return _copy_widths(self.shapes, self.axis, self.offsets)

    def store(self, pos, value, indices):
        dst = list(indices)
        dst[self.axis] = dst[self.axis] + self.offsets[pos]
        return tirx.BufferStore(self.output, value, dst)

    def copy(self, pos, width, linear):
        src = decode_index(linear * width, self.shapes[pos])
        if width > 1:
            lane = tirx.Var("lane", "int32")
            src[-1] = src[-1] + lane
        value = tirx.BufferLoad(self.inputs[pos], src)
        if self.widen:
            value = tirx.Cast(self.output.dtype, value)
        store = self.store(pos, value, src)
        if width > 1:
            store = tirx.For(lane, 0, width, tirx.ForKind.VECTORIZED, store)
        return store


def concat_layout(inputs, output):
    try:
        shapes = [static_shape(buffer) for buffer in inputs]
        plan = _concat_plan(shapes, static_shape(output))
    except ElementwiseScheduleError:
        return None
    if plan is None or any(b.dtype != inputs[0].dtype for b in inputs):
        return None
    return ConcatLayout(inputs, output, shapes, *plan)


def match_concat(func: tirx.PrimFunc) -> ConcatLayout | None:
    """Recognize a canonical cat, optionally followed by widening to float32."""
    if len(func.params) < 2 or any(param not in func.buffer_map for param in func.params):
        return None
    *inputs, output = (func.buffer_map[param] for param in func.params)
    layout = concat_layout(inputs, output)
    if layout is None or (layout.widen and output.dtype != "float32"):
        return None

    def reference(*xs):
        joined = topi.concatenate(xs, layout.axis)
        return topi.cast(joined, output.dtype) if layout.widen else joined

    return layout if matches_te(func, reference) else None


def try_schedule_concat(func: tirx.PrimFunc, config=None):
    layout = match_concat(func)
    if layout is None:
        return None
    widths = layout.widths(config)
    sizes = [math.prod(shape) // width for shape, width in zip(layout.shapes, widths, strict=True)]

    def emit(i, linear):
        return layout.copy(i, widths[i], linear), ()

    # All inputs have the same dtype and threads per tile. The lane count
    # therefore gives the relative volume transferred in one full round.
    allocate = partial(balanced_core_ranges, weights=widths)
    # Unroll scalar copies across rounds without widening an unaligned access.
    unroll = [4 if width == 1 else 1 for width in widths] if not layout.widen else None
    scheduled = make_grouped_simt_kernel(func, config, sizes, emit, allocate=allocate, unroll=unroll)
    if layout.widen:
        scheduled = scheduled.with_attr("tl.graph_schedule", "fused_concat_cast")
    if min(widths) != max(widths):
        scheduled = scheduled.with_attr("tl.graph_vector_widths", widths)
    return scheduled.with_attr("tl.graph_vector_width", min(widths))
