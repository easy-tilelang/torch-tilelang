"""Ascend graph schedule for a fixed-length ``embedding_bag`` (mode=sum).

The FX importer lowers ``F.embedding_bag`` (fixed indices-per-bag) to a
gather+reduction PrimFunc ``out[b, d] = sum_k weight[idx[b*K + k], d]``.  This
family rebuilds that computation as a SIMT kernel: batch rows map to cores,
``dim`` lanes are vector-friendly and contiguous, and the K-term sum is unrolled
with indirect row indexing into the (possibly huge) weight table.

Only the ``embedding_bag`` op produces this buffer signature, so the schedule
derives K from the static shapes rather than pattern-matching the reduction.
"""

from __future__ import annotations

import math

from tilelang import tvm
from tvm import tirx

from .elementwise import make_simt_kernel

_FLOAT_DTYPES = frozenset({"float16", "bfloat16", "float32"})
_INT_DTYPES = frozenset({"int32", "int64"})


def _static_shape(buffer):
    if buffer.scope() != "global":
        return None
    if str(buffer.dtype) not in _FLOAT_DTYPES | _INT_DTYPES:
        return None
    if not all(isinstance(value, tirx.IntImm) and int(value) > 0 for value in buffer.shape):
        return None
    if buffer.axis_separators or buffer.strides:
        return None
    if not isinstance(buffer.elem_offset, tirx.IntImm) or int(buffer.elem_offset) != 0:
        return None
    return tuple(int(value) for value in buffer.shape)


def try_schedule_embedding_bag(func: tirx.PrimFunc, config=None):
    """Schedule a fixed-K sum EmbeddingBag; return None when it is not one."""
    if len(func.params) < 3 or any(param not in func.buffer_map for param in func.params):
        return None
    buffers = [func.buffer_map[param] for param in func.params]
    output = buffers[-1]
    if str(output.dtype) not in _FLOAT_DTYPES:
        return None
    inputs = buffers[:-1]
    index_buffers = [buffer for buffer in inputs if str(buffer.dtype) in _INT_DTYPES]
    weight_buffers = [buffer for buffer in inputs if str(buffer.dtype) in _FLOAT_DTYPES]
    if len(index_buffers) != 1 or len(weight_buffers) != 1:
        return None
    indices, weight = index_buffers[0], weight_buffers[0]

    out_shape = _static_shape(output)
    weight_shape = _static_shape(weight)
    index_shape = _static_shape(indices)
    if out_shape is None or weight_shape is None or index_shape is None:
        return None
    if len(out_shape) != 2 or len(weight_shape) != 2:
        return None
    batch, dim = out_shape
    if weight_shape[-1] != dim:
        return None
    total = math.prod(index_shape)
    if total % batch != 0:
        return None
    bag = total // batch
    if bag <= 0:
        return None

    tile_size = int(getattr(config, "tile_size", 1024))
    threads = int(getattr(config, "threads", 128))
    num_cores = int(getattr(config, "num_cores", 32))
    if min(tile_size, threads, num_cores) <= 0 or threads > 1024:
        raise ValueError("Positive tile_size/num_cores and 1..1024 threads are required")

    size = batch * dim
    num_tiles = (size + tile_size - 1) // tile_size
    grid = min(num_cores, num_tiles)
    tiles_per_core = (num_tiles + grid - 1) // grid
    lane_steps = (tile_size + threads - 1) // threads

    core = tirx.Var("eb_core", "int32")
    thread = tirx.Var("eb_thread", "int32")
    tile_loop = tirx.Var("eb_tile", "int32")
    lane_loop = tirx.Var("eb_lane", "int32")

    tile = tile_loop * grid + core
    lane = lane_loop * threads + thread
    linear = tirx.Cast("int64", tile) * tile_size + tirx.Cast("int64", lane)
    row = linear // dim
    column = linear % dim

    value = None
    for k in range(bag):
        source_row = tirx.BufferLoad(indices, [row * bag + k])
        term = tirx.BufferLoad(weight, [source_row, column])
        value = term if value is None else tirx.Add(value, term)

    store = tirx.BufferStore(output, value, [row, column])
    guarded = tirx.IfThenElse(tirx.And(lane < tile_size, linear < size), store, None)
    body = tirx.For(lane_loop, 0, lane_steps, tirx.ForKind.SERIAL, guarded)
    body = tirx.For(tile_loop, 0, tiles_per_core, tirx.ForKind.SERIAL, body)
    scheduled = make_simt_kernel(func, body, core_var=core, thread_var=thread, grid=grid, threads=threads)

    from .operators import _finish

    return _finish(scheduled, func, "embedding_bag")
