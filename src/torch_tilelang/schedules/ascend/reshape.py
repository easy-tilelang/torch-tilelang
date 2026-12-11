"""Ascend graph schedule for a static reshape (flat identity copy).

A reshape between two row-major contiguous tensors keeps element order, so the
kernel is a flat copy: ``out[decode(i, out_shape)] = in[decode(i, in_shape)]``.
This lets ``view``/``reshape`` stay inside a partition instead of acting as a
native boundary.
"""

from __future__ import annotations

import math

from tvm import tirx

from .elementwise import has_reduction_block, make_simt_kernel

_FLOAT_DTYPES = frozenset({"float16", "bfloat16", "float32"})


def _static_shape(buffer):
    if buffer.scope() != "global":
        return None
    if str(buffer.dtype) not in _FLOAT_DTYPES:
        return None
    if not all(isinstance(value, tirx.IntImm) and int(value) > 0 for value in buffer.shape):
        return None
    if buffer.axis_separators or buffer.strides:
        return None
    if not isinstance(buffer.elem_offset, tirx.IntImm) or int(buffer.elem_offset) != 0:
        return None
    return tuple(int(value) for value in buffer.shape)


def _decode(linear, shape):
    coords = []
    remaining = linear
    for extent in reversed(shape):
        coords.append(remaining % extent)
        remaining = remaining // extent
    coords.reverse()
    return coords


def try_schedule_reshape(func: tirx.PrimFunc, config=None):
    if len(func.params) < 2 or any(param not in func.buffer_map for param in func.params):
        return None
    if has_reduction_block(func):
        # A same-numel reshape can match a reduction whose shapes look like an
        # identity copy (e.g. reducing a length-one axis with keepdim). Leave
        # real reductions to the reduction family so they keep their tag.
        return None
    buffers = [func.buffer_map[param] for param in func.params]
    output = buffers[-1]
    inputs = buffers[:-1]
    if len(inputs) != 1:
        return None
    source = inputs[0]
    if str(output.dtype) not in _FLOAT_DTYPES or str(source.dtype) != str(output.dtype):
        return None
    in_shape = _static_shape(source)
    out_shape = _static_shape(output)
    if in_shape is None or out_shape is None:
        return None
    if math.prod(in_shape) != math.prod(out_shape):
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
