"""Ascend graph schedule for a variable-length ``embedding_bag`` (mode=sum).

The FX importer lowers ``F.embedding_bag`` and the primary output of ATen
``embedding_bag`` to a gather+reduction PrimFunc
``out[b, d] = sum_{offsets[b] <= k < end[b]} weight[idx[k], d]``, where the
last bag ends at the length of the index vector.
This family rebuilds that computation as a SIMT kernel: batch rows map to
cores, ``dim`` lanes are vector-friendly and contiguous, and each bag's
length is read from ``offsets`` at runtime with indirect row indexing into the
(possibly huge) weight table.

A fused epilogue can preserve this buffer signature. Match the full
variable-length reduction before rebuilding it as a serial loop.
"""

from __future__ import annotations

from tvm import tirx

from ...config import _ScheduleConfig
from ...ops.embedding_bag import bag_end, match_embedding_bag, match_grouped_bags
from .elementwise import make_grouped_simt_kernel, make_tiled_simt_kernel
from .producer import SimtTask


def try_schedule_embedding_bag(func: tirx.PrimFunc, config=None):
    """Schedule a canonical single-table sum, with or without a final offset."""
    from .operators import _finish

    tasks = embedding_bag_tasks(func, config, (1,), grouped=False)
    if tasks is None:
        return None
    task, = tasks
    scheduled = make_tiled_simt_kernel(func, config, task.size, task.emit, prefix="eb")
    return _finish(scheduled, func, "embedding_bag")


def _bag_body(indices, offsets, weight, output, row, column, lanes=1):
    batch = int(output.shape[0])
    total = int(indices.shape[0])
    offset_dtype = str(offsets.dtype)
    start = tirx.BufferLoad(offsets, [row])
    end = bag_end(offsets, row, batch, total)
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
        index = tirx.Var("eb_index", indices.dtype)
        values = tirx.decl_buffer((lanes,), weight.dtype, name="eb_values", scope="local")

        def loop(body, kind=tirx.ForKind.SERIAL):
            lane = tirx.Var("lane", "int32")
            return tirx.For(lane, 0, lanes, kind, body(lane))

        init = loop(lambda j: tirx.BufferStore(acc, zero, [j]))
        update = tirx.SeqStmt([
            tirx.Bind(index, source_row),
            loop(lambda j: tirx.BufferStore(values, weight[index, column + j], [j]), tirx.ForKind.VECTORIZED),
            loop(lambda j: tirx.BufferStore(acc, acc[j] + values[j].astype(acc.dtype), [j])),
        ])
        store = loop(lambda j: tirx.BufferStore(output, acc[j].astype(output.dtype), [row, column + j]), tirx.ForKind.VECTORIZED)
        allocations = [acc, values]
    accumulate = tirx.For(bag, 0, length, tirx.ForKind.SERIAL, update)
    return tirx.SeqStmt([init, accumulate, store]), allocations


def _lanes(output, requested):
    # A full vector must fit inside a single, naturally aligned table row.
    return 4 if requested != 1 and int(output.shape[1]) % 4 == 0 else 1


def bag_vector_width(func, requested):
    """Return the maximum legal lane count across this group's output buffers."""
    count = int(func.attrs["tl.bag_group"])
    return max(_lanes(func.buffer_map[p], requested) for p in func.params[-count:])


def _bag_task(inputs, output, lanes):
    chunks = int(output.shape[1]) // lanes

    def emit(linear):
        return _bag_body(*inputs, output, linear // chunks, (linear % chunks) * lanes, lanes)

    return SimtTask(int(output.shape[0]) * chunks, lanes, emit, variable_work=True)


def embedding_bag_tasks(func, config, widths=None, *, grouped):
    """Make one task per table, preserving per-row and destination alignment."""
    buffers = match_grouped_bags(func) if grouped else match_embedding_bag(func)
    if buffers is None:
        return None
    count = int(func.attrs["tl.bag_group"]) if grouped else 1
    if widths is None:
        widths = (4,) * count
    if len(widths) != count:
        return None
    inputs, outputs = buffers[:-count], buffers[-count:]
    requested = getattr(config, "vector_width", _ScheduleConfig.vector_width)
    if grouped:
        requested = int(func.attrs.get("tl.horizontal_vector_width", requested))
    return tuple(
        _bag_task(inputs[3 * i:3 * i + 3], output, min(_lanes(output, requested), widths[i]))
        for i, output in enumerate(outputs)
    )


def try_schedule_grouped_bags(func, config):
    """Schedule one input triple and one output per table in a single launch."""
    from .operators import _finish

    tasks = embedding_bag_tasks(func, config, grouped=True)
    if tasks is None:
        return None
    scheduled = make_grouped_simt_kernel(func, config, [t.size for t in tasks], lambda i, linear: tasks[i].emit(linear))
    return _finish(scheduled, func, "grouped_embedding_bag")
