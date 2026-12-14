"""Check original FX references independently of the rewrite under test."""

import operator

import pytest
import torch
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from tests.unit.test_runtime import _cpu_backend
from torch_tilelang import GraphConfig, UnsupportedGraphError, backend
from torch_tilelang.fx_ops import reshape_contiguous


def _trace(fn, *args):
    gm = torch.fx.symbolic_trace(fn)
    FakeTensorProp(gm).propagate(*args)
    return gm


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
def test_module_with_custom_forward_is_never_replayed(monkeypatch, policy):
    module = torch.nn.Sequential(torch.nn.ReLU())
    x = torch.zeros(4)
    gm = _trace(module, x)
    gm.get_submodule("0").forward = lambda t: torch.relu(t.add_(1))
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy))(gm, (x,))
    for step in (1, 2):
        assert run(x).eq(step).all() and x.eq(step).all()
    assert not run.graph_report.partitions


def test_double_underscore_method_is_not_a_write(monkeypatch):
    graph = torch.fx.Graph()
    graph.output(graph.call_method("__pow__", (graph.placeholder("x"), 2)))
    gm = torch.fx.GraphModule({}, graph)
    x = torch.arange(4.0)
    FakeTensorProp(gm).propagate(x)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy="ordered", strict=True))(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    assert run.graph_report.partitions[0].compiled_calls == 1


def _inject_bad_view(gm, placeholders):
    # Reproduce a lost copy or out= write. Both the normalized Torch graph
    # and the compiled plan now agree on the same incorrect view.
    for node in gm.graph.nodes:
        if node.target in (torch.ops.aten.view_copy.default, torch.ops.aten.view_copy.out):
            node.target = reshape_contiguous
            node.kwargs = {}
    gm.recompile()


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
@pytest.mark.parametrize("fail_compile", [False, True])
def test_original_copy_survives_a_shared_rewrite_error(monkeypatch, policy, fail_compile):
    def model(x):
        return torch.ops.aten.view_copy.default(x, [2, 3]), torch.relu(x)

    x = torch.arange(6.0)
    gm = _trace(model, x)
    monkeypatch.setattr(backend, "_materialize_views", _inject_bad_view)
    compiler = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy))
    if fail_compile:
        def reject(*args, **kwargs):
            raise UnsupportedGraphError("deliberate compile failure")

        monkeypatch.setattr(backend, "build_runner", reject)
    run = compiler(gm, (x,))
    for _ in range(2):
        independent = x.clone()
        expected = gm(independent)
        actual = run(x)
        torch.testing.assert_close(actual, expected, check_stride=True)
        actual[0].add_(9)
        torch.testing.assert_close(x, independent)
        x.add_(1)
    part, = run.graph_report.partitions
    assert part.compiled_calls == 0 and part.fallback_calls == 2
    assert ("deliberate compile failure" if fail_compile else "aliasing") in part.fallback_reason


@pytest.mark.parametrize("strict", [False, True])
def test_effectful_source_rejected_before_any_partition_executes(monkeypatch, strict):
    def model(x, out):
        x.add_(1)
        return torch.ops.aten.view_copy.out(x, [2, 3], out=out), torch.relu(x)

    x, out = torch.zeros(6), torch.full((2, 3), -1.0)
    gm = _trace(model, x, out)
    monkeypatch.setattr(backend, "_materialize_views", _inject_bad_view)
    compiler = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy="ordered", strict=strict))
    if strict:
        with pytest.raises(UnsupportedGraphError, match="effectful source"):
            compiler(gm, (x, out))
        assert x.eq(0).all() and out.eq(-1).all()
        return
    run = compiler(gm, (x, out))
    assert not run.graph_report.partitions and "effectful source" in run.graph_report.fallback_reason
    for i in (1, 2):
        result, _ = run(x, out)
        assert result.data_ptr() == out.data_ptr()
        assert x.eq(i).all() and out.eq(i).all()


def test_missing_dependency_discards_rewrite_before_native_write(monkeypatch):
    def model(x, y):
        x.add_(1)
        return torch.add(x, y)

    def drop_operand(gm, placeholders):
        node, = (n for n in gm.graph.nodes if n.target is torch.add)
        node.args = (node.args[0], node.args[0])
        gm.recompile()

    monkeypatch.setattr(backend, "_materialize_views", drop_operand)
    x, y = torch.zeros(3), torch.full((3,), 7.0)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy="ordered"))(_trace(model, x, y), (x, y))
    assert "Unresolved source boundary" in run.graph_report.fallback_reason
    assert x.eq(0).all()
    assert run(x, y).eq(8).all() and x.eq(1).all()


@pytest.fixture
def force_fallback(monkeypatch):
    # Observe the partition reference independently of the normalized import.
    references = []
    prepare = backend._CompiledPartition._prepare

    def record(self, args):
        references.append(getattr(self, "reference", self.original).graph)
        return prepare(self, args)

    def reject(*args, **kwargs):
        raise UnsupportedGraphError("deliberate import failure")

    monkeypatch.setattr(backend._CompiledPartition, "_prepare", record)
    monkeypatch.setattr(backend, "fx_to_relax", reject)
    return references


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
def test_original_bmm_and_indexing_preserve_operand_order(monkeypatch, policy, force_fallback):
    def model(x, w, rows, cols):
        scores = torch.bmm(mat2=w.transpose(-1, -2), input=x)
        return scores[:, rows, cols]

    args = (torch.randn(2, 3, 4), torch.randn(2, 5, 4), torch.tensor([1, 0]), torch.tensor([-1, 1]))
    gm = _trace(model, *args)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy))(gm, args)
    for _ in range(2):
        torch.testing.assert_close(run(*args), gm(*args))
        args[1].add_(1)
    graph, = force_fallback
    assert any(n.target == "transpose" for n in graph.nodes)
    assert any(n.target is torch.bmm for n in graph.nodes)
    assert any(n.target is operator.getitem for n in graph.nodes)
    assert run.graph_report.partitions[0].fallback_calls == 2


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
def test_original_tuple_projections_survive_reordered_bag_operands(monkeypatch, policy, force_fallback):
    def model(weight, indices, offsets):
        bags = torch.ops.aten.embedding_bag.default(weight, indices, offsets)
        return bags[0], bags[0] + bags[0]

    args = (torch.arange(12.0).reshape(4, 3), torch.tensor([2, 0, 1]), torch.tensor([0, 1]))
    gm = _trace(model, *args)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy))(gm, args)
    for _ in range(2):
        torch.testing.assert_close(run(*args), gm(*args), check_stride=True)
        args[0].mul_(2)
    graph, = force_fallback
    assert sum(n.target is torch.ops.aten.embedding_bag.default for n in graph.nodes) == 1
    assert run.graph_report.partitions[0].fallback_calls == 2
