"""Partition index-producing expressions without inspecting tensor values."""

import pytest
import torch

from tests.unit._helpers import _cpu_backend, _cpu_kernel_compiler, _trace


def _compiler(func, config):
    if str(func.attrs["global_symbol"]).endswith("getitem"):
        return lambda x, i, j, out: out.copy_(x[:, i, j])
    return _cpu_kernel_compiler(func, config)


@pytest.mark.parametrize("with_metadata", [False, True], ids=["plain", "metadata"])
def test_shared_index_expression_crosses_native_calls(monkeypatch, with_metadata):
    def select(x, table, col):
        total = x.sum(-1)
        row = (total.abs() * 2).to(torch.int32)
        return table.relu()[:, row.reshape(-1), col], total + 1

    x = torch.tensor([[0.25, 0.25], [-0.75, -0.25]])
    args = x, torch.arange(-4., 8.).reshape(2, 3, 2), torch.tensor([0, 1])
    gm = _trace(select, *args) if with_metadata else torch.fx.symbolic_trace(select)
    run = _cpu_backend(monkeypatch, compiler=_compiler)(gm, args)
    for _ in range(2):
        torch.testing.assert_close(run(*args), select(*args))
        x.neg_()
    report = run.graph_report
    assert [n.target for n in report.native_nodes] == ["sum", "abs", "_operator.mul", "to"]
    part, = report.partitions
    assert part.compiled_calls == 2 and part.kernel_count == 3


def test_data_dependent_shape_can_determine_index_values(monkeypatch):
    def gather(x, table, row, col):
        shift = (x.sum(-1).long() == 1).nonzero().size(0)
        return table[:, row + shift, col]

    x = torch.tensor([[0.5, 0.5], [0., 0.]])
    args = x, torch.arange(6.).reshape(1, 3, 2), torch.tensor([0, 1]), torch.tensor([1, 0])
    run = _cpu_backend(monkeypatch, compiler=_compiler)(torch.fx.symbolic_trace(gather), args)
    for _ in range(2):
        torch.testing.assert_close(run(*args), gather(*args))
        x.zero_()
    assert run.graph_report.native_nodes[0].target == "sum"
    part, = run.graph_report.partitions
    assert part.compiled_calls == 2 and part.kernel_count == 1


@pytest.mark.parametrize("update", ["copy", "out"])
def test_index_write_may_alias_a_later_read(monkeypatch, update):
    def gather(x, table, dest, row, col):
        values = x.sum(-1).long()
        if update == "copy":
            dest.view(-1).copy_(values)
        else:
            torch.add(values, 0, out=dest)
        return table[:, row, col]

    row = torch.zeros(2, dtype=torch.long)
    x = torch.tensor([[0., 1.], [1., 1.]])
    args = x, torch.arange(6.).reshape(1, 3, 2), row.view(-1), row, torch.tensor([1, 0])
    gm = torch.fx.symbolic_trace(gather)
    run = _cpu_backend(monkeypatch, compiler=_compiler)(gm, args)
    torch.testing.assert_close(run(*args), torch.tensor([[3., 4.]]))
    assert run.graph_report.native_nodes[0].target == "sum"
    part, = run.graph_report.partitions
    assert part.compiled and part.kernel_count == 1


def test_index_metadata_dependency_leaves_table_computation_compiled(monkeypatch):
    def gather(x, table, col):
        scores = table.square()
        row = x.sum(-1).type_as(scores).long()
        return scores[:, row, col]

    args = torch.ones(2, 2), torch.arange(6.).reshape(1, 3, 2), torch.tensor([1, 0])
    run = _cpu_backend(monkeypatch, compiler=_compiler)(_trace(gather, *args), args)
    torch.testing.assert_close(run(*args), gather(*args))
    scores, lookup = run.graph_report.partitions
    assert scores.targets == ("square",)
    assert scores.compiled and lookup.compiled


def test_aten_bag_uses_torch_for_offsets_only(monkeypatch):
    def lookup(x, table, ids):
        off = torch.ops.aten._to_copy.default(x.sum(-1), dtype=torch.int64)
        return torch.ops.aten.embedding_bag.default(table.relu(), ids, off, mode=0)[0]

    args = torch.tensor([[0., 0.], [1., 1.]]), torch.randn(4, 8), torch.arange(4)
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(lookup), args)
    report = run.graph_report
    assert [n.target for n in report.native_nodes] == ["sum", "aten._to_copy.default"]
    part, = report.partitions
    assert part.targets[0] == "relu" and part.targets[1].endswith(".embedding_bag_sum")
