"""Ascend graph schedule for the advanced-index gather ``x[:, i, j]``.

The FX importer lowers ``getitem(x, (slice(None), i, j))`` to
``out[b, t] = x[b, i[t], j[t]]`` with integer index vectors.  Both index
tensors are data-dependent, so the elementwise family cannot prove bounds; this
family rebuilds the gather as a SIMT kernel that reads the int index buffers
and performs the indirect load directly.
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


def try_schedule_getitem(func: tirx.PrimFunc, config=None):
    """Schedule ``out[b, t] = x[b, i[t], j[t]]``; return None when not a match."""
    if len(func.params) < 4 or any(param not in func.buffer_map for param in func.params):
        return None
    buffers = [func.buffer_map[param] for param in func.params]
    output = buffers[-1]
    if str(output.dtype) not in _FLOAT_DTYPES:
        return None
    inputs = buffers[:-1]
    float_buffers = [buffer for buffer in inputs if str(buffer.dtype) in _FLOAT_DTYPES]
    int_buffers = [buffer for buffer in inputs if str(buffer.dtype) in _INT_DTYPES]
    if len(float_buffers) != 1 or len(int_buffers) != 2:
        return None
    data = float_buffers[0]
    first, second = int_buffers

    out_shape = _static_shape(output)
    data_shape = _static_shape(data)
    first_shape = _static_shape(first)
    second_shape = _static_shape(second)
    if out_shape is None or data_shape is None or first_shape is None or second_shape is None:
        return None
    if len(out_shape) != 2 or len(data_shape) != 3 or len(first_shape) != 1 or len(second_shape) != 1:
        return None
    batch, count = out_shape
    if data_shape[0] != batch or first_shape[0] != count or second_shape[0] != count:
        return None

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


def schedule_indexed_dot(func, config):
    """Compute only the requested FP32 dot products, without a [B,M,N] temporary."""
    from .operators import _finish

    x, y, ii, jj, output = [func.buffer_map[p] for p in func.params]
    batch, count = _static_shape(output)
    _, rows, width = _static_shape(x)
    _, cols, _ = _static_shape(y)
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
