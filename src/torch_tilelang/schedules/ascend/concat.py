"""Ascend graph schedule for concatenation along one axis.

The FX importer lowers ``torch.cat`` to a single output block whose elements
select among several inputs along one axis.  That block is not injective in the
elementwise sense (multiple inputs, piecewise select, and index expressions the
elementwise validator cannot bound-prove), so it needs its own family.

We rebuild an equivalent scalar expression with *clamped* input reads so every
load stays inside its buffer regardless of which branch is taken, then reuse the
same flattened SIMT launch template as the elementwise family.
"""

from __future__ import annotations

import math

from tvm import tirx, topi

from ...ops.matching import matches_te
from .elementwise import ElementwiseScheduleError, make_simt_kernel, static_shape


class ConcatScheduleError(ValueError):
    """The function is not a supported single-axis concatenation."""


def _concat_plan(inputs, output):
    """Return (axis, [(buffer, offset, length), ...]) for a single-axis concat."""
    out_shape = static_shape(output)
    in_shapes = [static_shape(buffer) for buffer in inputs]
    if not in_shapes:
        raise ConcatScheduleError("Concat requires at least one input")
    rank = len(out_shape)
    if any(len(shape) != rank for shape in in_shapes):
        raise ConcatScheduleError("Concat inputs must match the output rank")
    for axis in range(rank):
        if sum(shape[axis] for shape in in_shapes) != out_shape[axis]:
            continue
        others_ok = True
        for shape in in_shapes:
            for dim in range(rank):
                if dim != axis and shape[dim] != out_shape[dim]:
                    others_ok = False
                    break
            if not others_ok:
                break
        if not others_ok:
            continue
        offset = 0
        parts = []
        for buffer, shape in zip(inputs, in_shapes):
            length = shape[axis]
            if length <= 0:
                raise ConcatScheduleError("Concat inputs need positive axis extent")
            parts.append((buffer, offset, length))
            offset += length
        if offset != out_shape[axis]:
            continue
        return axis, parts
    raise ConcatScheduleError("Not a single-axis concatenation of the output")


def _clamp(value, low, high):
    low = tirx.IntImm(value.dtype, low)
    high = tirx.IntImm(value.dtype, high)
    return tirx.Select(value < low, low, tirx.Select(value > high, high, value))


def try_schedule_concat(func: tirx.PrimFunc, config=None):
    """Schedule a canonical cat, optionally followed by widening to float32."""
    if len(func.params) < 2 or any(param not in func.buffer_map for param in func.params):
        return None
    try:
        buffers = [func.buffer_map[param] for param in func.params]
        output = buffers[-1]
        inputs = buffers[:-1]
        axis, parts = _concat_plan(inputs, output)
    except (ElementwiseScheduleError, ConcatScheduleError):
        return None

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

    out_shape = static_shape(output)
    rank = len(out_shape)

    coords = [tirx.Var("concat_c%d" % i, "int64") for i in range(rank)]

    # Build the piecewise value with clamped (always in-bounds) source reads.
    def value_of(buffer, offset, length):
        index = coords[axis] - tirx.IntImm("int64", offset)
        clamped = _clamp(index, 0, length - 1)
        src = [clamped if dim == axis else coords[dim] for dim in range(rank)]
        in_range = tirx.And(coords[axis] >= tirx.IntImm("int64", offset),
                            coords[axis] < tirx.IntImm("int64", offset + length))
        return tirx.BufferLoad(buffer, src), in_range

    last_buffer, last_offset, last_length = parts[-1]
    expression, _ = value_of(last_buffer, last_offset, last_length)
    for buffer, offset, length in reversed(parts[:-1]):
        load, in_range = value_of(buffer, offset, length)
        expression = tirx.Select(in_range, load, expression)
    if widen:
        expression = tirx.Cast(output.dtype, expression)

    tile_size = int(getattr(config, "tile_size", 1024))
    threads = int(getattr(config, "threads", 128))
    num_cores = int(getattr(config, "num_cores", 32))
    if min(tile_size, threads, num_cores) <= 0 or threads > 1024:
        raise ConcatScheduleError("Positive tile_size/num_cores and 1..1024 threads are required")

    size = math.prod(out_shape)
    num_tiles = (size + tile_size - 1) // tile_size
    grid = min(num_cores, num_tiles)
    tiles_per_core = (num_tiles + grid - 1) // grid
    lane_steps = (tile_size + threads - 1) // threads

    core = tirx.Var("concat_core", "int32")
    thread = tirx.Var("concat_thread", "int32")
    tile_loop = tirx.Var("concat_tile", "int32")
    lane_loop = tirx.Var("concat_lane", "int32")

    tile = tile_loop * grid + core
    linear = tirx.Cast("int64", tile) * tile_size + tirx.Cast("int64", lane_loop * threads + thread)
    remaining = linear
    decoded = []
    for extent in reversed(out_shape):
        decoded.append(remaining % extent)
        remaining = remaining // extent
    decoded.reverse()

    value = tirx.stmt_functor.substitute(expression, dict(zip(coords, decoded)))
    store = tirx.BufferStore(output, value, decoded)
    guarded = tirx.IfThenElse(tirx.And((lane_loop * threads + thread) < tile_size, linear < size), store, None)
    body = tirx.For(lane_loop, 0, lane_steps, tirx.ForKind.SERIAL, guarded)
    body = tirx.For(tile_loop, 0, tiles_per_core, tirx.ForKind.SERIAL, body)
    scheduled = make_simt_kernel(func, body, core_var=core, thread_var=thread, grid=grid, threads=threads)
    if widen:
        scheduled = scheduled.with_attr("tl.graph_schedule", "fused_concat_cast")
    return scheduled.with_attr("tl.graph_vector_width", 1)
