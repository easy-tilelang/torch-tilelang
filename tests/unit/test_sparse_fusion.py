"""Selective sum-bag and indexed batched dot fusion without device execution."""

import operator

import pytest
import torch

from torch_tilelang.config import _ScheduleConfig
from torch_tilelang.frontend import fx_to_relax, import_partition
from torch_tilelang.fusion import kernel_count
from torch_tilelang.fx_ops import bmm_nt, embedding_bag_sum


def _bag_graph(flags, target=torch.nn.functional.embedding_bag):
    graph = torch.fx.Graph()
    idx, off = graph.placeholder("idx"), graph.placeholder("off")
    tables = [graph.placeholder(f"w{i}") for i in range(len(flags))]
    kwargs = {} if target is embedding_bag_sum else {"mode": "sum"}
    graph.output(tuple(
        graph.call_function(target, (idx, table, off), dict(kwargs, include_last_offset=last))
        for table, last in zip(tables, flags)
    ))
    inputs = [torch.arange(8), torch.arange(5) * 2] + [
        torch.randn(20 + i, i + 1) for i in range(len(flags))
    ]
    return torch.fx.GraphModule({}, graph), inputs


@pytest.mark.parametrize("count,launches", [(1, 1), (2, 1), (3, 1), (4, 1), (7, 1), (8, 1), (9, 1), (33, 2)])
@pytest.mark.parametrize("target", [torch.nn.functional.embedding_bag, embedding_bag_sum])
def test_grouped_bags_preserve_output_shapes(count, launches, target):
    gm, inputs = _bag_graph([False] * count, target)
    base = fx_to_relax(gm, inputs)
    grouped = fx_to_relax(gm, inputs, fuse_bags=True)
    assert kernel_count(base) == count
    assert kernel_count(grouped) == launches
    if count == 1:
        assert "grouped_embedding_bag" not in grouped
    for func in grouped.functions.values():
        if func.attrs is None or not func.attrs.get("tl.bag_group"):
            continue
        size = int(func.attrs["tl.bag_group"])
        assert 2 <= size <= 32
        assert abs(size - count / launches) < 1
        assert len(func.params) == 4 * size
        names = [func.buffer_map[param].name for param in func.params]
        assert len(set(names[-size:])) == size
    assert [tuple(map(int, info.shape.values)) for info in grouped["main"].ret_struct_info.fields] == [
        (5, i + 1) for i in range(count)
    ]


@pytest.mark.parametrize("convert", [fx_to_relax, import_partition])
def test_interleaved_placeholders_do_not_split_horizontal_groups(convert):
    gm, inputs = _bag_graph([False, False, False])
    # A partition may introduce an argument at its first use.
    tables = [node for node in gm.graph.nodes if node.op == "placeholder"][2:]
    calls = [node for node in gm.graph.nodes if node.op == "call_function"]
    for table, call in zip(tables[1:], calls[1:], strict=True):
        call.prepend(table)
    gm.graph.lint()
    gm.recompile()
    original = tuple(gm.graph.nodes)

    grouped = convert(gm, inputs, fuse_bags=True)
    assert kernel_count(grouped) == 1
    assert [int(info.shape[-1]) for info in grouped["main"].ret_struct_info.fields] == [1, 2, 3]
    assert tuple(gm.graph.nodes) == original
    assert kernel_count(convert(gm, inputs)) == 3


def test_incompatible_bag_splits_groups():
    gm, inputs = _bag_graph([False, False, True, False, False, False])
    mod = fx_to_relax(gm, inputs, fuse_bags=True)
    assert kernel_count(mod) == 3
    assert sorted(int(f.attrs["tl.bag_group"]) for f in mod.functions.values()
                  if f.attrs is not None and f.attrs.get("tl.bag_group")) == [2, 3]


def test_bag_consuming_previous_output_starts_new_group():
    def model(idx, off, a, b):
        first = torch.nn.functional.embedding_bag(idx, a, off, mode="sum")
        second = torch.nn.functional.embedding_bag(idx, first, off, mode="sum")
        third = torch.nn.functional.embedding_bag(idx, b, off, mode="sum")
        return first, second, third

    inputs = [torch.arange(4), torch.arange(4), torch.randn(8, 8), torch.randn(8, 4)]
    mod = fx_to_relax(torch.fx.symbolic_trace(model), inputs, fuse_bags=True)
    assert kernel_count(mod) == 2
    assert int(mod["grouped_embedding_bag"].attrs["tl.bag_group"]) == 2


def test_include_last_offset_keeps_separate_bags():
    def model(a, b, c, d, idx, off):
        return tuple(torch.nn.functional.embedding_bag(idx, w, off, mode="sum", include_last_offset=True)
                     for w in (a, b, c, d))

    gm = torch.fx.symbolic_trace(model)
    inputs = [torch.randn(12, 4) for _ in range(4)] + [torch.arange(8), torch.arange(5) * 2]
    assert kernel_count(fx_to_relax(gm, inputs, fuse_bags=True)) == 4


@pytest.mark.parametrize("shared,width,expected", [(False, 16, 1), (True, 16, 2), (False, 64, 2)])
def test_indexed_dot_requires_single_use_small_contraction(shared, width, expected):
    graph = torch.fx.Graph()
    lhs, rhs, ii, jj = [graph.placeholder(name) for name in ("lhs", "rhs", "ii", "jj")]
    product = graph.call_function(bmm_nt, (lhs, rhs))
    pairs = graph.call_function(operator.getitem, (product, (slice(None), ii, jj)))
    graph.output((product, pairs) if shared else pairs)
    gm = torch.fx.GraphModule({}, graph)
    args = [torch.randn(4, 5, width), torch.randn(4, 7, width), torch.arange(4), torch.arange(4)]
    assert kernel_count(fx_to_relax(gm, args)) == 2
    mod = fx_to_relax(gm, args, fuse_gather=True)
    assert kernel_count(mod) == expected
    assert ("indexed_dot" in mod) == (expected == 1)


@pytest.mark.parametrize("width,shared", [(1, False), (8, False), (8, True), (33, False)])
def test_indexed_dot_from_unmodified_torch_graph(width, shared):
    def compute(x, y, i, j):
        product = torch.bmm(x, y.transpose(1, 2))
        selected = product[:, i, j]
        return (product, selected) if shared else selected

    gm = torch.fx.symbolic_trace(compute)
    args = [torch.randn(2, 5, width), torch.randn(2, 7, width), torch.arange(4), torch.arange(4)]
    original = str(gm.graph)
    baseline = fx_to_relax(gm, args)
    candidate = fx_to_relax(gm, args, fuse_gather=True)
    eligible = not shared and 2 <= width <= 32
    assert kernel_count(baseline) == 3
    assert kernel_count(candidate) == (1 if eligible else 3)
    assert ("indexed_dot" in candidate) == eligible
    assert str(gm.graph) == original


@pytest.mark.parametrize("capacity,kernels", [(1, 9), (2, 5), (3, 3), (5, 2), (9, 1)])
def test_same_graph_adapts_to_horizontal_budget(capacity, kernels):
    gm, inputs = _bag_graph([False] * 9)
    mod = fx_to_relax(gm, inputs, fuse_bags=True, horizontal_capacity=capacity)
    assert kernel_count(mod) == kernels


def test_each_simt_function_captures_only_one_bag():
    from tvm import tirx
    from torch_tilelang.schedules.ascend import schedule_primfunc

    gm, inputs = _bag_graph([False] * 9)
    mod = fx_to_relax(gm, inputs, fuse_bags=True)
    func = schedule_primfunc(mod["grouped_embedding_bag"])
    captures = []

    def inspect_vf(block):
        if not isinstance(block, tirx.SBlock) or block.name_hint != "SIMT_VF":
            return
        buffers = set()

        def record(stmt):
            if isinstance(stmt, (tirx.BufferLoad, tirx.BufferStore)) and stmt.buffer.scope() == "global":
                buffers.add(stmt.buffer.data)

        tirx.stmt_functor.post_order_visit(block.body, record)
        captures.append(len(buffers))

    tirx.stmt_functor.post_order_visit(func.body, inspect_vf)
    assert captures == [4] * 9


@pytest.mark.parametrize("dims,requested,expected", [
    ((16, 8), 0, 2), ((16, 7), 4, 1), ((3, 5), 0, 0), ((16, 8), 1, 0),
])
def test_grouped_bag_vectorization_per_table(dims, requested, expected):
    from tvm import tirx
    from torch_tilelang.autotune import Schedule, schedule_module
    from torch_tilelang.schedules.ascend import schedule_primfunc
    from torch_tilelang.schedules.ascend.embedding_bag import bag_vector_width

    gm, inputs = _bag_graph([False, False])
    inputs[2:] = [torch.randn(20, dim) for dim in dims]
    mod = fx_to_relax(gm, inputs, fuse_bags=True)
    assert bag_vector_width(mod["grouped_embedding_bag"], requested) == (4 if expected else 1)

    def vector_loops(module):
        func = schedule_primfunc(module["grouped_embedding_bag"], _ScheduleConfig(vector_width=requested))
        loops = []

        def record(node):
            if isinstance(node, tirx.For) and node.kind == tirx.ForKind.VECTORIZED:
                loops.append(int(node.extent))

        tirx.stmt_functor.post_order_visit(func.body, record)
        return loops

    # One contiguous load and one store per vectorized table.
    assert vector_loops(mod) == [4, 4] * expected
    scalar = schedule_module(mod, {"tl.bag_group": bag_vector_width}, Schedule(2, 32, 128, 1))
    assert not vector_loops(scalar)
