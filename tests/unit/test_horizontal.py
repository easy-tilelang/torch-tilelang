"""Partition legality and index semantics without device execution."""

import operator

import pytest
import torch
from torch.nn import functional as F

from torch_tilelang.horizontal import HorizontalRule, independent_regions
from torch_tilelang.indexed import compatible, operands


def test_dependencies_and_unrelated_calls_are_boundaries():
    def model(a, b):
        u, v = a + 1, b + 2
        w = u + v
        barrier = torch.sin(w)
        return w, barrier + 1, b + 3

    gm = torch.fx.symbolic_trace(model)
    rule = HorizontalRule(lambda n, _: n.target is operator.add, None)
    groups = [nodes for nodes, _ in independent_regions(gm.graph, {}, [rule])]
    assert [len(g) for g in groups] == [2, 1, 2]
    assert all(not set(g).intersection(n.all_input_nodes) for g in groups for n in g)


@pytest.mark.parametrize("kwargs", [
    {"mode": "max"}, {"mode": "mean"}, {"padding_idx": 0}, {"max_norm": 1.0},
    {"include_last_offset": True}, {"sparse": True}, {"scale_grad_by_freq": True},
])
def test_only_pure_segmented_sum_is_admitted(kwargs):
    graph = torch.fx.Graph()
    table, ids, offsets = [graph.placeholder(name) for name in ("table", "ids", "offsets")]
    good = graph.call_function(F.embedding_bag, (ids, table), {"offsets": offsets, "mode": "sum"})
    assert operands(good) == (table, ids, offsets)
    node = graph.call_function(F.embedding_bag, (ids, table, offsets), {"mode": "sum", **kwargs})
    assert operands(node) is None


def test_index_roles_are_checked_independently_of_float_graphs():
    table = torch.zeros(7, 3)
    ids = torch.arange(5)
    offsets = torch.tensor([0, 0, 2])
    assert compatible(table, ids, offsets)
    assert compatible(table.half(), ids.int(), offsets.int())
    assert not compatible(table, ids.float(), offsets)
    assert not compatible(table, ids, offsets.int())
    assert not compatible(table, ids[1:], offsets)
    assert not compatible(table.t(), ids, offsets)
    assert not compatible(table.requires_grad_(), ids, offsets)


@pytest.mark.parametrize("columns", [1, 16])
def test_physical_weight_layout_and_index_width(columns):
    from torch_tilelang import fx_to_relax
    from torch_tilelang.fusion import kernel_count, make_fusion_candidate
    from torch_tilelang.schedules.ascend.schedule import schedule_primfunc
    from tvm import tirx

    def model(x, w, bias):
        return F.relu(F.linear(x, w, bias))

    inputs = [torch.randn(s).half() for s in ((33, 32), (columns, 32), (columns,))]
    mod = make_fusion_candidate(fx_to_relax(torch.fx.symbolic_trace(model), inputs))
    assert kernel_count(mod) == 1
    product, = (f for f in mod.functions.values() if isinstance(f, tirx.PrimFunc))
    scheduled = schedule_primfunc(product)
    assert scheduled.attrs["tl.graph_schedule"] == "gemm_epilogue"
    assert tuple(map(int, scheduled.buffer_map[scheduled.params[1]].shape)) == (columns, 32)


@pytest.mark.parametrize("case", ["escaped", "row_slice", "barrier", "pair"])
def test_sampled_product_requires_single_use_and_paired_coordinates(case):
    from torch_tilelang.sampled import _operands

    def model(a, b, i, j):
        product = torch.bmm(a, b)
        if case == "escaped":
            return product, product[:, i, j]
        if case == "barrier":
            other = a.sin()
            return product[:, i, j], other
        if case == "row_slice":
            return product[1:, i, j]
        return product[:, i, j]

    gm = torch.fx.symbolic_trace(model)
    product = next(n for n in gm.graph.nodes if n.target is torch.bmm)
    assert (_operands(product, product.next) is not None) == (case == "pair")


def test_rejected_native_region_skips_rechecking_device_layout(monkeypatch):
    from torch_tilelang import GraphConfig, backend

    gm = torch.fx.symbolic_trace(lambda x: x + 1)
    report = backend.PartitionReport("region")
    config = GraphConfig(fusion="profile", partition_policy="fusion")
    partition = backend._CompiledPartition(gm, config, report, lambda *args: lambda x: x + 2)
    x = torch.ones(2)
    torch.testing.assert_close(partition(x), gm(x))
    assert not report.fusion_decision.accepted

    def fail(*args, **kwargs):
        pytest.fail("native-only region retried specialization")

    monkeypatch.setattr(backend, "_signature", fail)
    torch.testing.assert_close(partition(x * 2), gm(x * 2))
    assert not report.compiled and report.fallback_calls == 2


@pytest.mark.skipif(not hasattr(torch._C._autograd, "_get_data_attr"), reason="Requires Dynamo's Tensor.data accessor")
@pytest.mark.parametrize("storage", ["linear", "blocked", "unknown"])
def test_candidate_groups_check_alias_source_storage(monkeypatch, storage):
    from torch_tilelang import ordered

    graph = torch.fx.Graph()
    weight = graph.placeholder("weight")
    alias = graph.call_function(torch._C._autograd._get_data_attr, (weight,))
    first = graph.call_function(torch.relu, (alias,))
    last = graph.call_function(torch.relu, (first,))
    graph.output(last)

    def discover(graph, placeholders):
        yield (first, last), torch.relu

    monkeypatch.setattr(ordered, "has_linear_npu_storage", lambda value: storage != "blocked")
    placeholders = {} if storage == "unknown" else {weight: torch.ones(2)}
    groups = ordered._candidate_groups(graph, placeholders, [discover], True)
    assert tuple(groups) == ((first, last) if storage == "linear" else ())


def test_candidate_cannot_skip_intervening_effect():
    from torch_tilelang.ordered import _candidate_groups

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    left = graph.call_function(torch.relu, (x,))
    graph.call_method("zero_", (x,))
    right = graph.call_function(torch.relu, (x,))
    graph.output((left, right))

    def discover(graph, placeholders):
        yield (left, right), torch.relu

    assert not _candidate_groups(graph, {}, [discover], True)
