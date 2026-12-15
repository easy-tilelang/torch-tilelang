"""Ascend graph schedule for a variable-length ``embedding_bag`` (mode=sum).

The FX importer lowers ``F.embedding_bag`` and the primary output of ATen
``embedding_bag`` to a gather+reduction PrimFunc
``out[b, d] = sum_{k < offsets[b+1]-offsets[b]} weight[idx[offsets[b] + k], d]``.
This family rebuilds that computation as a SIMT kernel: batch rows map to
cores, ``dim`` lanes are vector-friendly and contiguous, and each bag's
length is read from ``offsets`` at runtime with indirect row indexing into the
(possibly huge) weight table.

A fused epilogue can preserve this buffer signature. Match the full
variable-length reduction before rebuilding it as a serial loop.
"""

from __future__ import annotations

import math

from tvm import tirx

from ...horizontal import core_ranges
from ...ops.embedding_bag import embedding_bag, grouped_embedding_bag
from ...ops.matching import FLOAT_DTYPES, INDEX_DTYPES, match_buffers, matches_te
from .elementwise import make_core_kernel, make_simt_kernel, make_simt_vf

_INDICES = (1, INDEX_DTYPES)
_TABLE = (2, FLOAT_DTYPES)


def try_schedule_embedding_bag(func: tirx.PrimFunc, config=None):
    """Schedule a canonical single-table sum, with or without a final offset."""
    buffers = match_buffers(func, _INDICES, _INDICES, _TABLE, _TABLE)
    if buffers is None:
        return None
    indices, offsets, weight, output = buffers
    batch, dim = map(int, output.shape)
    num_offsets = int(offsets.shape[0])
    if num_offsets not in (batch, batch + 1):
        return None
    include_last = num_offsets == batch + 1
    if not matches_te(func, lambda idx, off, table: embedding_bag(idx, off, table, include_last)):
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

    body_stmt, allocations = _bag_body(indices, offsets, weight, output, row, column, include_last)
    guarded = tirx.IfThenElse(tirx.And(lane < tile_size, linear < size), body_stmt, None)
    body = tirx.For(lane_loop, 0, lane_steps, tirx.ForKind.SERIAL, guarded)
    body = tirx.For(tile_loop, 0, tiles_per_core, tirx.ForKind.SERIAL, body)
    scheduled = make_simt_kernel(func, body, core_var=core, thread_var=thread, grid=grid, threads=threads, allocations=allocations)

    from .operators import _finish

    return _finish(scheduled, func, "embedding_bag")


def _bag_body(indices, offsets, weight, output, row, column, include_last, lanes=1):
    batch = int(output.shape[0])
    total = int(indices.shape[0])
    offset_dtype = str(offsets.dtype)
    start = tirx.BufferLoad(offsets, [row])
    if include_last:
        end = tirx.BufferLoad(offsets, [row + 1])
    else:
        next_start = tirx.BufferLoad(offsets, [tirx.min(row + 1, batch - 1)])
        end = tirx.Select(row + 1 < batch, next_start, tirx.const(total, offset_dtype))
    length = tirx.Cast("int32", end - start)

    bag = tirx.Var("eb_k", "int32")
    position = tirx.min(start + tirx.Cast(offset_dtype, bag), tirx.const(total - 1, offset_dtype))
    source_row = tirx.BufferLoad(indices, [position])
    acc = tirx.decl_buffer((lanes,), "float32", name="eb_acc", scope="local")
    zero = tirx.const(0, acc.dtype)
    if lanes == 1:
        init = tirx.BufferStore(acc, zero, [0])
        update = tirx.BufferStore(acc, acc[0] + weight[source_row, column].astype(acc.dtype), [0])
        store = tirx.BufferStore(output, acc[0].astype(output.dtype), [row, column])
        allocations = [acc]
    else:
        # Load one index per bag step. Only the contiguous transfers are
        # vectorized, keeping the original order and dtype of each reduction.
        index = tirx.decl_buffer((1,), indices.dtype, name="eb_index", scope="local")
        values = tirx.decl_buffer((lanes,), weight.dtype, name="eb_values", scope="local")

        def loop(body, kind=tirx.ForKind.SERIAL):
            lane = tirx.Var("lane", "int32")
            return tirx.For(lane, 0, lanes, kind, body(lane))

        init = loop(lambda j: tirx.BufferStore(acc, zero, [j]))
        update = tirx.SeqStmt([
            tirx.BufferStore(index, source_row, [0]),
            loop(lambda j: tirx.BufferStore(values, weight[index[0], column + j], [j]), tirx.ForKind.VECTORIZED),
            loop(lambda j: tirx.BufferStore(acc, acc[j] + values[j].astype(acc.dtype), [j])),
        ])
        store = loop(lambda j: tirx.BufferStore(output, acc[j].astype(output.dtype), [row, column + j]), tirx.ForKind.VECTORIZED)
        allocations = [acc, index, values]
    accumulate = tirx.For(bag, 0, length, tirx.ForKind.SERIAL, update)
    return tirx.SeqStmt([init, accumulate, store]), allocations


def _lanes(output, requested):
    # A full vector must fit inside a single, naturally aligned table row.
    return 4 if requested != 1 and int(output.shape[1]) % 4 == 0 else 1


def bag_vector_width(func, requested):
    """Return the maximum legal lane count across this group's output buffers."""
    count = int(func.attrs["tl.bag_group"])
    return max(_lanes(func.buffer_map[p], requested) for p in func.params[-count:])


def try_schedule_grouped_bags(func, config):
    """Schedule one input triple and one output per table in a single launch."""
    from .operators import _finish

    marker = func.attrs.get("tl.bag_group") if func.attrs is not None else None
    if not isinstance(marker, (int, tirx.IntImm)):
        return None
    count = int(marker)
    if count < 2 or len(func.params) != 4 * count:
        return None
    signature = (_INDICES, _INDICES, _TABLE) * count + (_TABLE,) * count
    buffers = match_buffers(func, *signature)
    if buffers is None or not matches_te(func, grouped_embedding_bag, num_outputs=count):
        return None
    inputs, outputs = buffers[:-count], buffers[-count:]
    threads = int(getattr(config, "threads", 128))
    cores = int(getattr(config, "num_cores", 32))
    if cores < 1 or not 0 < threads <= 1024:
        raise ValueError("Grouped bags need positive num_cores and 1..1024 threads")
    core = tirx.Var("core", "int32")
    requested = getattr(config, "vector_width", 0)
    widths = [_lanes(b, requested) for b in outputs]
    sizes = [math.prod(map(int, b.shape)) // lanes for b, lanes in zip(outputs, widths)]
    ranges = core_ranges([math.ceil(size / threads) for size in sizes], cores)
    branches = []
    for i, (size, span) in enumerate(zip(sizes, ranges)):
        indices, offsets, weight = inputs[3 * i:3 * i + 3]
        output = outputs[i]
        lanes = widths[i]
        chunks = int(output.shape[1]) // lanes
        thread = tirx.Var(f"thread_{i}", "int32")
        step = tirx.Var(f"step_{i}", "int32")
        linear = (tirx.Cast("int64", step) * len(span) + (core - span.start)) * threads + thread
        store, allocations = _bag_body(indices, offsets, weight, output, linear // chunks,
                                       (linear % chunks) * lanes, False, lanes)
        loop = tirx.For(step, 0, math.ceil(size / (threads * len(span))), tirx.ForKind.SERIAL,
                        tirx.IfThenElse(linear < size, store, None))
        # Dispatch before entering SIMT. Each VF captures only one table's
        # buffers, independent of the number of tables in the launch.
        vf = make_simt_vf(loop, thread, threads, allocations, i)
        branches.append(tirx.IfThenElse(tirx.And(core >= span.start, core < span.stop), vf, None))
    scheduled = make_core_kernel(func, tirx.SeqStmt(branches), core, max(span.stop for span in ranges))
    return _finish(scheduled, func, "grouped_embedding_bag")
