"""Partition index-producing expressions without inspecting tensor values."""

import operator

import pytest
import torch

from tests.unit._helpers import _cpu_backend, _trace


@pytest.mark.parametrize("with_metadata", [False, True], ids=["plain", "metadata"])
def test_shared_index_expression_crosses_native_calls(monkeypatch, with_metadata):
    def select(x, table, col):
        total = x.sum(-1)
        row = (total.abs() * 2).to(torch.int32)
        return table.relu()[:, row.reshape(-1), col], total + 1

    x = torch.tensor([[0.25, 0.25], [-0.75, -0.25]])
    args = x, torch.arange(-4.0, 8.0).reshape(2, 3, 2), torch.tensor([0, 1])
    gm = _trace(select, *args) if with_metadata else torch.fx.symbolic_trace(select)
    run = _cpu_backend(monkeypatch)(gm, args)
    for _ in range(2):
        torch.testing.assert_close(run(*args), select(*args))
        x.neg_()
    report = run.graph_report
    assert [n.target for n in report.native_nodes] == ["sum", "abs", "_operator.mul", "to"]
    (part,) = report.partitions
    assert part.compiled_calls == 2 and part.kernel_count == 3


def test_data_dependent_shape_can_determine_index_values(monkeypatch):
    def gather(x, table, row, col):
        shift = (x.sum(-1).long() == 1).nonzero().size(0)
        return table[:, row + shift, col]

    x = torch.tensor([[0.5, 0.5], [0.0, 0.0]])
    args = x, torch.arange(6.0).reshape(1, 3, 2), torch.tensor([0, 1]), torch.tensor([1, 0])
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(gather), args)
    for _ in range(2):
        torch.testing.assert_close(run(*args), gather(*args))
        x.zero_()
    assert run.graph_report.native_nodes[0].target == "sum"
    (part,) = run.graph_report.partitions
    assert part.compiled_calls == 2 and part.kernel_count == 1


@pytest.mark.parametrize("update", ["copy", "aten", "out"])
def test_index_write_may_alias_a_later_read(monkeypatch, update):
    def gather(x, table, dest, row, col):
        values = x.sum(-1).long()
        if update == "copy":
            dest.view(-1).copy_(values)
        elif update == "aten":
            torch.ops.aten.copy_(dest, values)
        else:
            torch.add(values, 0, out=dest)
        return table[:, row, col]

    row = torch.zeros(2, dtype=torch.long)
    x = torch.tensor([[0.0, 1.0], [1.0, 1.0]])
    args = x, torch.arange(6.0).reshape(1, 3, 2), row.view(-1), row, torch.tensor([1, 0])
    gm = torch.fx.symbolic_trace(gather)
    run = _cpu_backend(monkeypatch)(gm, args)
    torch.testing.assert_close(run(*args), torch.tensor([[3.0, 4.0]]))
    assert run.graph_report.native_nodes[0].target == "sum"
    (part,) = run.graph_report.partitions
    assert part.compiled and part.kernel_count == 1


@pytest.mark.parametrize("update", [operator.iadd, operator.isub])
def test_augmented_assignment_rechecks_row_aliases(monkeypatch, update):
    # Preserve the call_function form produced by Dynamo for += and -=.
    graph = torch.fx.Graph()
    x, table, dest, row, col = (graph.placeholder(name) for name in ("x", "table", "dest", "row", "col"))
    values = graph.call_method("long", (graph.call_method("sum", (x, -1)),))
    graph.call_function(update, (dest, values))
    graph.output(graph.call_function(operator.getitem, (table, (slice(None), row, col))))
    gm = torch.fx.GraphModule({}, graph)
    x = torch.tensor([[0.0, 1.0], [1.0, 1.0]])
    table = torch.arange(6.0).reshape(1, 3, 2)
    row, col = torch.zeros(2, dtype=torch.long), torch.tensor([1, 0])
    run = _cpu_backend(monkeypatch)(gm, (x, table, row.clone(), row, col))

    for shared in (False, True, False):
        row.zero_()
        dest = row.view(-1) if shared else row.clone()
        result = run(x, table, dest, row, col)
        expected = update(torch.zeros_like(row), x.sum(-1).long())
        torch.testing.assert_close(dest, expected)
        torch.testing.assert_close(result, table[:, expected if shared else torch.zeros_like(row), col])
        assert bool(run.graph_report.fallback_reason) == shared
    assert run.graph_report.partitions[0].targets == ("sum",)
    assert all(p.compiled_calls == 2 for p in run.graph_report.partitions)


def test_index_metadata_dependency_leaves_table_computation_compiled(monkeypatch):
    def gather(x, table, col):
        scores = table.square()
        row = x.sum(-1).type_as(scores).long()
        return scores[:, row, col]

    args = torch.ones(2, 2), torch.arange(6.0).reshape(1, 3, 2), torch.tensor([1, 0])
    run = _cpu_backend(monkeypatch)(_trace(gather, *args), args)
    torch.testing.assert_close(run(*args), gather(*args))
    scores, lookup = run.graph_report.partitions
    assert scores.targets == ("square",)
    assert scores.compiled and lookup.compiled


def test_aten_bag_uses_torch_for_offsets_only(monkeypatch):
    def lookup(x, table, ids):
        off = torch.ops.aten._to_copy.default(x.sum(-1), dtype=torch.int64)
        return torch.ops.aten.embedding_bag.default(table.relu(), ids, off, mode=0)[0]

    args = torch.tensor([[0.0, 0.0], [1.0, 1.0]]), torch.randn(4, 8), torch.arange(4)
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(lookup), args)
    report = run.graph_report
    assert [n.target for n in report.native_nodes] == ["sum", "aten._to_copy.default"]
    (part,) = report.partitions
    assert part.targets[0] == "relu" and part.targets[1] == "aten.embedding_bag.default"


@pytest.mark.parametrize("update", ["copy", "out"])
def test_index_write_rechecks_shared_storage_before_execution(monkeypatch, update):
    def gather(x, table, dest, row, col):
        values = x.sum(-1).long()
        if update == "copy":
            dest.view(-1).copy_(values)
        else:
            torch.add(values, 0, out=dest)
        return table[:, row, col]

    x = torch.tensor([[0.0, 1.0], [1.0, 1.0]])
    row = torch.zeros(4, dtype=torch.long)[1:3]
    args = (x, torch.arange(6.0).reshape(1, 3, 2), row.clone(), row, torch.tensor([1, 0]))
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(gather), args)
    report = run.graph_report
    assert report.partitions[0].targets == ("sum",)
    for shared in (False, True, False):
        row.zero_()
        dest = row.view(-1) if shared else args[2]
        result = run(*args[:2], dest, *args[3:])
        torch.testing.assert_close(result, torch.tensor([[3.0, 4.0] if shared else [1.0, 0.0]]))
        assert bool(report.fallback_reason) == shared
    assert all(part.compiled_calls == 2 for part in report.partitions)


@pytest.mark.parametrize("rebind", [False, True])
def test_index_write_through_intermediate_storage(monkeypatch, rebind):
    def gather(x, table, dest, row, col):
        if rebind:
            dest.set_(row)
        dest.copy_(x.sum(-1).long())
        if not rebind:
            row.copy_(dest)
        return table[:, row, col]

    x = torch.tensor([[0.0, 1.0], [1.0, 1.0]])
    row = torch.zeros(2, dtype=torch.long)
    args = (x, torch.arange(6.0).reshape(1, 3, 2), row.clone(), row, torch.tensor([1, 0]))
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(gather), args)
    torch.testing.assert_close(run(*args), torch.tensor([[3.0, 4.0]]))
    assert "sum" in [n.target for n in run.graph_report.native_nodes]


def test_index_write_into_a_separate_allocation(monkeypatch):
    def gather(x, table, row, col):
        scratch = x * 2
        scratch[:, 0].copy_(x.sum(-1))
        return scratch, table[:, row, col]

    args = torch.randn(2, 2), torch.arange(6.0).reshape(1, 3, 2), torch.tensor([0, 2]), torch.tensor([1, 0])
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(gather), args)
    torch.testing.assert_close(run(*args), gather(*args))
    assert not any(n.target == "sum" for n in run.graph_report.native_nodes)


def test_index_write_aliases_through_separate_buffer_imports(monkeypatch):
    def lookup(x, dest, row, table):
        dest.copy_(x.sum(-1).long())
        return table.index_select(0, row)

    data = bytearray(32)
    dest, row = (torch.frombuffer(data, dtype=torch.long, count=2, offset=8) for _ in range(2))
    args = torch.ones(2, 2), dest, row, torch.arange(4.0)
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(lookup), args)
    torch.testing.assert_close(run(*args), torch.tensor([2.0, 2.0]))
    assert "sum" in [n.target for n in run.graph_report.native_nodes]
