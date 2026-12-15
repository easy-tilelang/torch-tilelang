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
from .elementwise import ElementwiseScheduleError, make_simt_kernel, static_shape


def _decode(linear, shape):
    coords = []
    remaining = linear
    for extent in reversed(shape):
        coords.append(remaining % extent)
        remaining = remaining // extent
    coords.reverse()
    return coords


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

    tile_size = int(getattr(config, "tile_size", 1024))
    threads = int(getattr(config, "threads", 128))
    num_cores = int(getattr(config, "num_cores", 32))
    if min(tile_size, threads, num_cores) <= 0 or threads > 1024:
        raise ValueError("Positive tile_size/num_cores and 1..1024 threads are required")

    size = math.prod(out_shape)
    num_tiles = (size + tile_size - 1) // tile_size
    grid = min(num_cores, num_tiles)
    tiles_per_core = (num_tiles + grid - 1) // grid
    lane_steps = (tile_size + threads - 1) // threads

    core = tirx.Var("rs_core", "int32")
    thread = tirx.Var("rs_thread", "int32")
    tile_loop = tirx.Var("rs_tile", "int32")
    lane_loop = tirx.Var("rs_lane", "int32")

    tile = tile_loop * grid + core
    lane = lane_loop * threads + thread
    linear = tirx.Cast("int64", tile) * tile_size + tirx.Cast("int64", lane)
    out_index = _decode(linear, out_shape)
    in_index = _decode(linear, in_shape)
    value = tirx.BufferLoad(source, in_index)
    store = tirx.BufferStore(output, value, out_index)
    guarded = tirx.IfThenElse(tirx.And(lane < tile_size, linear < size), store, None)
    body = tirx.For(lane_loop, 0, lane_steps, tirx.ForKind.SERIAL, guarded)
    body = tirx.For(tile_loop, 0, tiles_per_core, tirx.ForKind.SERIAL, body)
    scheduled = make_simt_kernel(func, body, core_var=core, thread_var=thread, grid=grid, threads=threads)

    from .operators import _finish

    return _finish(scheduled, func, "reshape")
