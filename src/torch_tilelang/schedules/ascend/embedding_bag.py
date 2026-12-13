"""Ascend graph schedule for a variable-length ``embedding_bag`` (mode=sum).

The FX importer lowers ``F.embedding_bag`` and the primary output of ATen
``embedding_bag`` to a gather+reduction PrimFunc
``out[b, d] = sum_{k < offsets[b+1]-offsets[b]} weight[idx[offsets[b] + k], d]``.
This family rebuilds that computation as a SIMT kernel: batch rows map to
cores, ``dim`` lanes are vector-friendly and contiguous, and each bag's
length is read from ``offsets`` at runtime with indirect row indexing into the
(possibly huge) weight table.

Only the ``embedding_bag`` op produces this buffer signature, so the schedule
derives the bag layout from the static shapes rather than pattern-matching the
reduction.
"""

from __future__ import annotations

import math

from tvm import tirx

from .elementwise import make_core_kernel, make_simt_kernel, make_simt_vf
from ...horizontal import core_ranges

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
    if len(index_buffers) != 2 or len(weight_buffers) != 1:
        return None
    indices, offsets = index_buffers
    weight = weight_buffers[0]

    out_shape = _static_shape(output)
    weight_shape = _static_shape(weight)
    index_shape = _static_shape(indices)
    offsets_shape = _static_shape(offsets)
    if out_shape is None or weight_shape is None or index_shape is None or offsets_shape is None:
        return None
    if len(out_shape) != 2 or len(weight_shape) != 2:
        return None
    batch, dim = out_shape
    if weight_shape[-1] != dim:
        return None
    if offsets_shape not in ((batch,), (batch + 1,)):
        return None
    include_last = offsets_shape == (batch + 1,)
    total = math.prod(index_shape)
    if total <= 0:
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

    body_stmt, acc = _bag_body(indices, offsets, weight, output, row, column, include_last)
    guarded = tirx.IfThenElse(tirx.And(lane < tile_size, linear < size), body_stmt, None)
    body = tirx.For(lane_loop, 0, lane_steps, tirx.ForKind.SERIAL, guarded)
    body = tirx.For(tile_loop, 0, tiles_per_core, tirx.ForKind.SERIAL, body)
    scheduled = make_simt_kernel(func, body, core_var=core, thread_var=thread, grid=grid, threads=threads, allocations=[acc])

    from .operators import _finish

    return _finish(scheduled, func, "embedding_bag")


def _bag_body(indices, offsets, weight, output, row, column, include_last):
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
    term = tirx.BufferLoad(weight, [source_row, column])

    acc = tirx.decl_buffer((1,), output.dtype, name="eb_acc", scope="local")
    accumulate = tirx.For(
        bag, 0, length, tirx.ForKind.SERIAL,
        tirx.BufferStore(acc, tirx.Add(tirx.BufferLoad(acc, [0]), term), [0]),
    )
    body_stmt = tirx.SeqStmt([
        tirx.BufferStore(acc, tirx.const(0, output.dtype), [0]),
        accumulate,
        tirx.BufferStore(output, tirx.BufferLoad(acc, [0]), [row, column]),
    ])
    return body_stmt, acc


def schedule_grouped_bags(func, config):
    """Schedule one input triple and one output per table in a single launch."""
    from .operators import _finish

    buffers = [func.buffer_map[p] for p in func.params]
    count = int(func.attrs["tl.bag_group"])
    if count < 2 or len(buffers) != 4 * count or any(_static_shape(b) is None for b in buffers):
        raise ValueError("Grouped bags require three dense inputs and one dense output per table")
    inputs, outputs = buffers[:-count], buffers[-count:]
    threads = int(getattr(config, "threads", 128))
    cores = int(getattr(config, "num_cores", 32))
    if cores < 1 or not 0 < threads <= 1024:
        raise ValueError("Grouped bags need positive num_cores and 1..1024 threads")
    core = tirx.Var("core", "int32")
    sizes = [math.prod(_static_shape(b)) for b in outputs]
    ranges = core_ranges([math.ceil(size / threads) for size in sizes], cores)
    branches = []
    for i, (size, span) in enumerate(zip(sizes, ranges)):
        indices, offsets, weight = inputs[3 * i:3 * i + 3]
        output = outputs[i]
        dim = int(output.shape[1])
        thread = tirx.Var(f"thread_{i}", "int32")
        step = tirx.Var(f"step_{i}", "int32")
        linear = (tirx.Cast("int64", step) * len(span) + (core - span.start)) * threads + thread
        store, acc = _bag_body(indices, offsets, weight, output, linear // dim, linear % dim, False)
        loop = tirx.For(step, 0, math.ceil(size / (threads * len(span))), tirx.ForKind.SERIAL,
                        tirx.IfThenElse(linear < size, store, None))
        # Dispatch before entering SIMT. Each VF captures only one table's
        # buffers, independent of the number of tables in the launch.
        vf = make_simt_vf(loop, thread, threads, [acc], i)
        branches.append(tirx.IfThenElse(tirx.And(core >= span.start, core < span.stop), vf, None))
    scheduled = make_core_kernel(func, tirx.SeqStmt(branches), core, max(span.stop for span in ranges))
    return _finish(scheduled, func, "grouped_embedding_bag")
