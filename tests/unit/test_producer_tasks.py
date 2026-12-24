"""Per-output SIMT computations keep the original buffer ABI before remapping."""

import pytest

from tests._ir import nodes
from torch_tilelang.config import _ScheduleConfig
from torch_tilelang.ops.embedding_bag import embedding_bag, grouped_embedding_bag
from torch_tilelang.ops.indexing import gather, indexed_dot
from torch_tilelang.ops.normalization import MARKER
from torch_tilelang.schedules.ascend.producer import producer_tasks
from tvm import te, tirx


def _check_task(func, task, inputs, output):
    stmt, allocations = task.emit(tirx.Var("linear", "int64"))
    loads, stores = nodes(stmt, tirx.BufferLoad), nodes(stmt, tirx.BufferStore)
    reads = {op.buffer for op in loads if op.buffer.scope() == "global"}
    writes = [op.buffer for op in stores if op.buffer.scope() == "global"]
    locals_ = {op.buffer for op in loads + stores if op.buffer.scope() == "local"}
    assert reads == {func.buffer_map[p] for p in inputs}
    assert len(writes) == 1 and writes[0].same_as(func.buffer_map[output])
    assert locals_ == set(allocations)


def _broadcast_chain():
    x = te.placeholder((3, 8), name="x")
    y = te.placeholder((8,), name="y")
    product = te.compute(x.shape, lambda i, j: x[i, j] * y[j], name="product")
    out = te.compute(x.shape, lambda i, j: product[i, j] + x[i, j], name="out")
    return te.create_prim_func([x, y, out], "int64")


@pytest.mark.parametrize("cap", [1, 2, 4])
def test_inlined_broadcast_keeps_input_buffers_and_rounding(cap):
    func = _broadcast_chain()
    task, = producer_tasks(func, None, (cap,))
    assert (task.size, task.width) == (24 // cap, cap)
    assert "-ffp-contract=off" in task.flags and "-cce-simt-fpmath-combine=false" in task.flags
    _check_task(func, task, func.params[:-1], func.params[-1])


def test_aligned_destination_does_not_vectorize_strided_reads():
    x = te.placeholder((8, 4), name="x")
    out = te.compute((4, 8), lambda i, j: x[j, i], name="transposed")
    func = te.create_prim_func([x, out], "int64")
    task, = producer_tasks(func, None, (4,))
    assert (task.size, task.width) == (32, 1)
    _check_task(func, task, func.params[:-1], func.params[-1])


@pytest.mark.parametrize("marker", ["tl.indexed_dot", "tl.bag_group", MARKER, "tirx.is_scheduled"])
def test_marked_program_cannot_fall_through_to_elementwise(marker):
    assert producer_tasks(_broadcast_chain().with_attr(marker, 1), None, (4,)) is None


@pytest.mark.parametrize("dot", [False, True])
def test_paired_indices_keep_both_live_index_inputs(dot):
    data = [te.placeholder((3, 4, 6), name="x")]
    if dot:
        data.append(te.placeholder((3, 5, 6), name="y"))
    args = [*data, te.placeholder((7,), "int32", name="i"), te.placeholder((7,), "int64", name="j")]
    func = te.create_prim_func([*args, (indexed_dot if dot else gather)(*args)], "int64")
    if dot:
        assert producer_tasks(func, None, (4,)) is None
        func = func.with_attr("tl.indexed_dot", 1)
    task, = producer_tasks(func, None, (4,))
    assert (task.size, task.width) == (21, 1)
    _check_task(func, task, func.params[:-1], func.params[-1])


def _table(dim, name):
    return [
        te.placeholder((7,), "int64", name=f"idx_{name}"),
        te.placeholder((4,), "int32", name=f"off_{name}"),
        te.placeholder((11, dim), name=f"table_{name}"),
    ]


def test_single_bag_with_terminal_offset_uses_local_output_extent():
    inputs = _table(8, "a")
    func = te.create_prim_func([*inputs, embedding_bag(*inputs, True)], "int64")
    task, = producer_tasks(func, _ScheduleConfig(vector_width=1), (4,))
    assert (task.size, task.width) == (24, 1)
    _check_task(func, task, func.params[:-1], func.params[-1])


def test_grouped_bags_keep_table_order_and_horizontal_width():
    inputs = [*_table(8, "a"), *_table(3, "b")]
    func = te.create_prim_func([*inputs, *grouped_embedding_bag(*inputs)], "int64").with_attr("tl.bag_group", 2)
    assert producer_tasks(func, None, (4,)) is None
    assert producer_tasks(func.with_attr("tl.indexed_dot", 1), None, (4, 1)) is None
    tasks = producer_tasks(func, None, (2, 1))
    assert [(t.size, t.width) for t in tasks] == [(16, 2), (12, 1)]
    for i, task in enumerate(tasks):
        _check_task(func, task, func.params[3 * i:3 * i + 3], func.params[-2 + i])
    scalar = func.with_attr({"tl.horizontal_threads": 128, "tl.horizontal_cores": 8, "tl.horizontal_vector_width": 1})
    assert [t.width for t in producer_tasks(scalar, None, (4, 1))] == [1, 1]
