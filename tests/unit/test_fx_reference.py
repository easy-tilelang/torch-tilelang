"""Check original FX references independently of the rewrite under test."""

import operator

import pytest
import torch
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from tests.unit._helpers import _cpu_backend, _trace
from torch_tilelang import UnsupportedGraphError, fx_graph, optimizer
from torch_tilelang.partition import CompiledPartition
from torch_tilelang.fusion import GraphValidationError
from torch_tilelang.fx_ops import reshape_contiguous


def test_module_with_custom_forward_is_never_replayed(monkeypatch):
    module = torch.nn.Sequential(torch.nn.ReLU())
    x = torch.zeros(4)
    gm = _trace(module, x)
    gm.get_submodule("0").forward = lambda t: torch.relu(t.add_(1))
    run = _cpu_backend(monkeypatch)(gm, (x,))
    for step in (1, 2):
        assert run(x).eq(step).all() and x.eq(step).all()
    assert not run.graph_report.partitions


def test_double_underscore_method_is_not_a_write(monkeypatch):
    graph = torch.fx.Graph()
    graph.output(graph.call_method("__pow__", (graph.placeholder("x"), 2)))
    gm = torch.fx.GraphModule({}, graph)
    x = torch.arange(4.0)
    FakeTensorProp(gm).propagate(x)
    run = _cpu_backend(monkeypatch)(gm, (x,))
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


@pytest.mark.parametrize("fail_compile", [False, True])
def test_original_copy_survives_a_shared_rewrite_error(monkeypatch, fail_compile):
    def model(x):
        return torch.ops.aten.view_copy.default(x, [2, 3]), torch.relu(x)

    x = torch.arange(6.0)
    gm = _trace(model, x)
    monkeypatch.setattr(fx_graph, "materialize_views", _inject_bad_view)
    compiler = _cpu_backend(monkeypatch)
    if fail_compile:
        def reject(*args, **kwargs):
            raise UnsupportedGraphError("deliberate compile failure")

        monkeypatch.setattr(optimizer, "build_runner", reject)
    run = compiler(gm, (x,))
    expected_error = UnsupportedGraphError if fail_compile else GraphValidationError
    with pytest.raises(expected_error, match="deliberate compile failure" if fail_compile else "aliasing"):
        run(x)
    part, = run.graph_report.partitions
    assert part.compiled_calls == part.fallback_calls == 0
    torch.testing.assert_close(x, torch.arange(6.0))


def test_effectful_source_rejected_before_any_partition_executes(monkeypatch):
    def model(x, out):
        x.add_(1)
        return torch.ops.aten.view_copy.out(x, [2, 3], out=out), torch.relu(x)

    x, out = torch.zeros(6), torch.full((2, 3), -1.0)
    gm = _trace(model, x, out)
    monkeypatch.setattr(fx_graph, "materialize_views", _inject_bad_view)
    compiler = _cpu_backend(monkeypatch)
    with pytest.raises(UnsupportedGraphError, match="effectful source"):
        compiler(gm, (x, out))
    assert x.eq(0).all() and out.eq(-1).all()


def test_missing_dependency_discards_rewrite_before_native_write(monkeypatch):
    def model(x, y):
        x.add_(1)
        return torch.add(x, y)

    def drop_operand(gm, placeholders):
        node, = (n for n in gm.graph.nodes if n.target is torch.add)
        node.args = (node.args[0], node.args[0])
        gm.recompile()

    monkeypatch.setattr(fx_graph, "materialize_views", drop_operand)
    x, y = torch.zeros(3), torch.full((3,), 7.0)
    with pytest.raises(UnsupportedGraphError, match="Unresolved source boundary"):
        _cpu_backend(monkeypatch)(_trace(model, x, y), (x, y))
    assert x.eq(0).all()


@pytest.fixture
def force_fallback(monkeypatch):
    # Observe the partition reference independently of the normalized import.
    references = []
    prepare = CompiledPartition._prepare

    def record(self, args, *rest):
        references.append(getattr(self, "reference", self.original).graph)
        return prepare(self, args, *rest)

    def reject(*args, **kwargs):
        raise UnsupportedGraphError("deliberate import failure")

    monkeypatch.setattr(CompiledPartition, "_prepare", record)
    monkeypatch.setattr(optimizer, "import_partition", reject)
    return references


def test_original_bmm_and_indexing_preserve_operand_order(monkeypatch, force_fallback):
    def model(x, w, rows, cols):
        scores = torch.bmm(mat2=w.transpose(-1, -2), input=x)
        return scores[:, rows, cols]

    args = (torch.randn(2, 3, 4), torch.randn(2, 5, 4), torch.tensor([1, 0]), torch.tensor([-1, 1]))
    gm = _trace(model, *args)
    run = _cpu_backend(monkeypatch)(gm, args)
    for _ in range(2):
        torch.testing.assert_close(run(*args), gm(*args))
        args[1].add_(1)
    graph, = force_fallback
    assert any(n.target == "transpose" for n in graph.nodes)
    assert any(n.target is torch.bmm for n in graph.nodes)
    assert any(n.target is operator.getitem for n in graph.nodes)
    assert run.graph_report.partitions[0].fallback_calls == 2


def test_original_tuple_projections_survive_reordered_bag_operands(monkeypatch, force_fallback):
    def model(weight, indices, offsets):
        bags = torch.ops.aten.embedding_bag.default(weight, indices, offsets)
        return bags[0], bags[0] + bags[0]

    args = (torch.arange(12.0).reshape(4, 3), torch.tensor([2, 0, 1]), torch.tensor([0, 1]))
    gm = _trace(model, *args)
    run = _cpu_backend(monkeypatch)(gm, args)
    for _ in range(2):
        torch.testing.assert_close(run(*args), gm(*args), check_stride=True)
        args[0].mul_(2)
    graph, = force_fallback
    assert sum(n.target is torch.ops.aten.embedding_bag.default for n in graph.nodes) == 1
    assert run.graph_report.partitions[0].fallback_calls == 2


def test_native_profile_rejects_user_dispatch_but_supports_default_device():
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch_tilelang.fx_reference import can_profile_reference, requires_native_dispatch

    x = torch.nn.Parameter(torch.ones(3), requires_grad=False)
    x.tag = "metadata"
    assert not requires_native_dispatch((x,))
    with torch.device("cpu"):
        assert can_profile_reference((x,))
        with torch.overrides.TorchFunctionMode():
            assert not can_profile_reference((x,))
    with TorchDispatchMode():
        assert not can_profile_reference((x,))
    x.relu = lambda: x
    assert requires_native_dispatch((x,))
    assert not can_profile_reference((x,))


def test_standalone_native_reshape_preserves_variadic_arguments(monkeypatch):
    x = torch.arange(6.)
    gm = torch.fx.symbolic_trace(lambda x: x.reshape(2, -1).sin().relu())
    run = _cpu_backend(monkeypatch)(gm, (x,))
    expected = gm(x)
    torch.testing.assert_close(run(x), expected)
    calls = []

    def reshape(*shape):
        calls.append(shape)
        return torch.Tensor.reshape(x, *shape)

    x.reshape = reshape
    torch.testing.assert_close(run(x), expected)
    assert calls == [(2, -1)]
    part, = run.graph_report.partitions
    assert part.node_names == ("relu",) and part.compiled_calls == 2


def test_tensor_override_bypasses_cached_plan_and_candidate_validation(monkeypatch):
    x = torch.arange(-2., 3.)
    gm = torch.fx.symbolic_trace(lambda x: x.relu() + 1)
    run = _cpu_backend(monkeypatch)(gm, (x,))
    part, = run.graph_report.partitions
    expected = gm(x)
    torch.testing.assert_close(run(x), expected)
    calls = []

    def activate():
        calls.append(1)
        return x.square()

    x.relu = activate
    for step in (1, 2):
        torch.testing.assert_close(run(x), x.square() + 1)
        assert len(calls) == part.fallback_calls == step
        assert "dispatch" in part.fallback_reason
    del x.relu
    torch.testing.assert_close(run(x), expected)
    assert part.compiled_calls == 2 and part.fallback_reason is None


def test_tensor_override_preserves_side_effects_before_native_index_error(monkeypatch):
    x = torch.randn(2, 3, 4)
    index = torch.tensor([0, 1])
    gm = torch.fx.symbolic_trace(lambda x, i: x.relu()[:, i, i])
    calls = []

    def activate():
        calls.append(1)
        result = x.square()
        x.add_(1)
        return result

    def compile_kernel(func, _):
        if "relu" in str(func.attrs["global_symbol"]):
            return lambda data, out: out.copy_(torch.relu(data))
        return lambda data, rows, cols, out: out.copy_(data[:, rows, cols])

    x.relu = activate
    run = _cpu_backend(monkeypatch, compiler=compile_kernel)(gm, (x, index))
    initial = x.clone()
    torch.testing.assert_close(run(x, index), initial.square()[:, index, index])
    torch.testing.assert_close(x, initial + 1)
    part, = run.graph_report.partitions
    assert part.fallback_calls == 1 and part.fusion_decision is None and len(calls) == 1
    index.fill_(3)
    with pytest.raises(IndexError, match="index 3 is out of bounds"):
        run(x, index)
    assert len(calls) == 2
    torch.testing.assert_close(x, initial + 2)


@pytest.mark.parametrize("warm", [True, False])
def test_custom_mode_observes_one_call_and_does_not_change_cached_dispatch(monkeypatch, warm):
    x = torch.arange(-3., 4.)
    gm = torch.fx.symbolic_trace(lambda x: x.relu() + 1)
    run = _cpu_backend(monkeypatch)(gm, (x,))
    calls = []

    class UseSquare(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.Tensor.relu:
                calls.append(1)
                return args[0].square()
            return func(*args, **(kwargs or {}))

    if warm:
        torch.testing.assert_close(run(x), gm(x))
    with UseSquare():
        actual = run(x)
    torch.testing.assert_close(actual, x.square() + 1)
    assert calls == [1]
    torch.testing.assert_close(run(-x), gm(-x))
    part, = run.graph_report.partitions
    assert part.fallback_calls == 1 and part.compiled_calls == 1 + warm
