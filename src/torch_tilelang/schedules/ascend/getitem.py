"""Ascend graph schedule for the advanced-index gather ``x[:, i, j]``.

The FX importer lowers ``getitem(x, (slice(None), i, j))`` to
``out[b, t] = x[b, i[t], j[t]]`` with integer index vectors.  Both index
tensors are data-dependent, so the elementwise family cannot prove bounds; this
family rebuilds the gather as a SIMT kernel that reads the int index buffers
and performs the indirect load directly.
"""

from __future__ import annotations

import math

from tvm import tirx

from ...ops.indexing import gather, indexed_dot
from .elementwise import make_simt_kernel
from .matching import FLOAT_DTYPES, INDEX_DTYPES, match_buffers, matches_te

_INDICES = (1, INDEX_DTYPES)


def try_schedule_getitem(func: tirx.PrimFunc, config=None):
    """Schedule ``out[b, t] = x[b, i[t], j[t]]``; return None when not a match."""
    buffers = match_buffers(func, (3, FLOAT_DTYPES), _INDICES, _INDICES, (2, FLOAT_DTYPES))
    if buffers is None:
        return None
    data, first, second, output = buffers
    if int(first.shape[0]) != int(second.shape[0]) or not matches_te(func, gather):
        return None
    batch, count = map(int, output.shape)

    tile_size = int(getattr(config, "tile_size", 1024))
    threads = int(getattr(config, "threads", 128))
    num_cores = int(getattr(config, "num_cores", 32))
    if min(tile_size, threads, num_cores) <= 0 or threads > 1024:
        raise ValueError("Positive tile_size/num_cores and 1..1024 threads are required")

    size = batch * count
    num_tiles = (size + tile_size - 1) // tile_size
    grid = min(num_cores, num_tiles)
    tiles_per_core = (num_tiles + grid - 1) // grid
    lane_steps = (tile_size + threads - 1) // threads

    core = tirx.Var("gi_core", "int32")
    thread = tirx.Var("gi_thread", "int32")
    tile_loop = tirx.Var("gi_tile", "int32")
    lane_loop = tirx.Var("gi_lane", "int32")

    tile = tile_loop * grid + core
    lane = lane_loop * threads + thread
    linear = tirx.Cast("int64", tile) * tile_size + tirx.Cast("int64", lane)
    row = linear // count
    position = linear % count

    i_index = tirx.BufferLoad(first, [position])
    j_index = tirx.BufferLoad(second, [position])
    value = tirx.BufferLoad(data, [row, i_index, j_index])
    store = tirx.BufferStore(output, value, [row, position])
    guarded = tirx.IfThenElse(tirx.And(lane < tile_size, linear < size), store, None)
    body = tirx.For(lane_loop, 0, lane_steps, tirx.ForKind.SERIAL, guarded)
    body = tirx.For(tile_loop, 0, tiles_per_core, tirx.ForKind.SERIAL, body)
    scheduled = make_simt_kernel(func, body, core_var=core, thread_var=thread, grid=grid, threads=threads)

    from .operators import _finish

    return _finish(scheduled, func, "getitem")


def try_schedule_indexed_dot(func, config):
    """Compute only the requested FP32 dot products, without a [B,M,N] temporary."""
    from .operators import _finish

    marker = func.attrs.get("tl.indexed_dot") if func.attrs is not None else None
    if not isinstance(marker, (int, tirx.IntImm)) or int(marker) != 1:
        return None
    operand = (3, ("float32",))
    buffers = match_buffers(func, operand, operand, _INDICES, _INDICES, (2, ("float32",)))
    if buffers is None:
        return None
    x, y, ii, jj, output = buffers
    batch, rows, width = map(int, x.shape)
    batch_y, cols, width_y = map(int, y.shape)
    count = int(ii.shape[0])
    if (batch, width, count) != (batch_y, width_y, int(jj.shape[0])) or not matches_te(func, indexed_dot):
        return None
    threads = int(getattr(config, "threads", 128))
    grid = min(int(getattr(config, "num_cores", 32)), math.ceil(batch * count / threads))
    if not 0 < threads <= 1024 or grid < 1:
        raise ValueError("Invalid indexed dot launch shape")
    core = tirx.Var("core", "int32")
    lane = tirx.Var("lane", "int32")
    step = tirx.Var("step", "int32")
    linear = (tirx.Cast("int64", step) * grid + core) * threads + lane
    b, t = linear // count, linear % count

    def wrap(index, extent):
        v = tirx.BufferLoad(index, [t])
        return tirx.Select(v < 0, v + extent, v)

    i, j = wrap(ii, rows), wrap(jj, cols)
    acc = tirx.decl_buffer((1,), "float32", name="dot_acc", scope="local")
    k = tirx.Var("k", "int32")
    product = tirx.BufferLoad(x, [b, i, k]) * tirx.BufferLoad(y, [b, j, k])
    body = tirx.SeqStmt([
        tirx.BufferStore(acc, tirx.const(0, "float32"), [0]),
        tirx.For(k, 0, width, tirx.ForKind.UNROLLED,
                 tirx.BufferStore(acc, tirx.BufferLoad(acc, [0]) + product, [0])),
        tirx.BufferStore(output, tirx.BufferLoad(acc, [0]), [b, t]),
    ])
    loop = tirx.For(step, 0, math.ceil(batch * count / (threads * grid)), tirx.ForKind.SERIAL,
                    tirx.IfThenElse(linear < batch * count, body, None))
    scheduled = make_simt_kernel(func, loop, core_var=core, thread_var=lane, grid=grid, threads=threads, allocations=[acc])
    return _finish(scheduled, func, "indexed_dot")
