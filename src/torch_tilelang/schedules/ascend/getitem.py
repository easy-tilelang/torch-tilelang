"""Ascend SIMT schedules for paired advanced indexing and indexed dot products.

The graph runner checks each live index vector against the corresponding
extent before launch. Both schedules use the canonical negative-index rule.
"""

from __future__ import annotations

import math

from tvm import tirx

from ...config import schedule_limits
from ...ops.indexing import match_gather, match_indexed_dot, normalize_index
from .elementwise import make_simt_kernel, make_tiled_simt_kernel


def try_schedule_getitem(func: tirx.PrimFunc, config=None):
    """Schedule ``out[b, t] = x[b, i[t], j[t]]``; return None when not a match."""
    buffers = match_gather(func)
    if buffers is None:
        return None
    data, first, second, output = buffers
    batch, count = map(int, output.shape)

    def emit(linear):
        row, position = linear // count, linear % count
        i_index = normalize_index(tirx.BufferLoad(first, [position]), int(data.shape[1]))
        j_index = normalize_index(tirx.BufferLoad(second, [position]), int(data.shape[2]))
        value = tirx.BufferLoad(data, [row, i_index, j_index])
        return tirx.BufferStore(output, value, [row, position]), ()

    scheduled = make_tiled_simt_kernel(func, config, batch * count, emit, prefix="gi")

    from .operators import _finish

    return _finish(scheduled, func, "getitem")


def try_schedule_indexed_dot(func, config):
    """Compute only the requested FP32 dot products, without a [B,M,N] temporary."""
    from .operators import _finish

    buffers = match_indexed_dot(func)
    if buffers is None:
        return None
    x, y, ii, jj, output = buffers
    batch, rows, width = map(int, x.shape)
    cols, count = int(y.shape[1]), int(ii.shape[0])
    _, threads, cores = schedule_limits(config)
    grid = min(cores, math.ceil(batch * count / threads))
    core = tirx.Var("core", "int32")
    lane = tirx.Var("lane", "int32")
    step = tirx.Var("step", "int32")
    linear = (tirx.Cast("int64", step) * grid + core) * threads + lane
    b, t = linear // count, linear % count

    i = normalize_index(tirx.BufferLoad(ii, [t]), rows)
    j = normalize_index(tirx.BufferLoad(jj, [t]), cols)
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
