"""Check view storage and writes against Torch before the FX rewrite."""

import pytest
import torch

from tests.unit._helpers import _cpu_backend, _trace
from torch_tilelang import UnsupportedGraphError, build_runner, fx_to_relax, semantics

aten = torch.ops.aten


def _data():
    return torch.arange(6.0).reshape(3, 2)


@pytest.mark.parametrize("use_out", [False, True])
def test_view_copy_keeps_output_contract(monkeypatch, use_out):
    def model(x, buf):
        copied = aten.view_copy.out(x, [2, 3], out=buf) if use_out else aten.view_copy.default(x, [2, 3])
        return copied, torch.relu(x)

    x, buf = _data(), torch.full((2, 3), -1.0)
    gm = _trace(model, x, buf)
    backend = _cpu_backend(monkeypatch)
    run = backend(gm, (x, buf))
    for _ in range(2):
        buf.fill_(-1)
        reference, ref_buf = x.clone(), buf.clone()
        expected = model(reference, ref_buf)
        actual = run(x, buf)
        torch.testing.assert_close(actual, expected, check_stride=True)
        torch.testing.assert_close(buf, ref_buf)
        assert actual[0].data_ptr() != x.data_ptr()
        assert (actual[0].data_ptr() == buf.data_ptr()) == use_out
        actual[0].add_(11)
        torch.testing.assert_close(x, reference)
        x.add_(1)
    report = run.graph_report
    assert report.partitions and all(p.compiled_calls == 2 and not p.fallback_calls for p in report.partitions)


def test_copy_write_does_not_mutate_original_input(monkeypatch):
    def model(x):
        y = aten.view_copy.default(x, [2, 3])
        y.add_(1)
        return torch.relu(x), y

    x, reference = _data(), _data()
    run = _cpu_backend(monkeypatch)(_trace(model, x), (x,))
    torch.testing.assert_close(run(x), model(reference))
    torch.testing.assert_close(x, reference)
    assert run.graph_report.partitions[0].compiled_calls == 1


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: x.view(2, -1),
        lambda x: x.view(size=[2, -1]),
        lambda x: x.reshape(2, 3),
        lambda x: x.reshape(shape=(2, 3)),
        lambda x: torch.reshape(x, (2, -1)),
        lambda x: torch.reshape(input=x, shape=(2, -1)),
        lambda x: aten.view.default(x, (2, -1)),
        lambda x: aten.reshape.default(x, (2, -1)),
        lambda x: aten.view.default(self=x, size=[2, 3]),
        lambda x: aten.reshape.default(self=x, shape=[2, -1]),
    ],
)
def test_dense_reshape_aliases_in_both_entry_points(fn):
    x = _data()
    gm = _trace(fn, x)
    assert semantics.trace(gm, (x,)).outputs.op == "view"
    raw = torch.fx.symbolic_trace(fn)
    original = str(raw.graph)
    for graph in (raw, gm):
        mod = fx_to_relax(graph, (x,))
        runner = build_runner(mod, kernel_compiler=lambda *_: pytest.fail("A view must not launch a kernel"))
        y = runner(x)
        torch.testing.assert_close(y, fn(x), check_stride=True)
        assert runner.kernel_count == 0 and y.data_ptr() == x.data_ptr()
        y[0, 0] = -10
        assert x[0, 0].item() == -10
    assert str(raw.graph) == original


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: aten.view_copy.default(x, [2, 3]),
        lambda x: aten.view_copy.dtype(x, torch.float32),
        lambda x: aten.view.dtype(x, torch.float32),
        lambda x: x.view(dtype=torch.float32),
        lambda x: x.view(torch.float32),
        lambda x: aten._unsafe_view.default(x, [2, 3]),
        lambda x: aten.view_as.default(x, x),
        lambda x: aten.reshape_as.default(x, x),
    ],
)
def test_other_storage_contracts_stay_native(fn):
    x = _data()
    gm = _trace(fn, x)
    original = str(gm.graph)
    assert all(semantics.partition(gm, (x,)).values())
    assert str(gm.graph) == original
    with pytest.raises(UnsupportedGraphError):
        fx_to_relax(gm, (x,))


@pytest.mark.parametrize(
    "fn",
    [
        pytest.param(lambda x: x.clone(), id="method-copy"),
        pytest.param(lambda x: torch.clone(x), id="function-copy"),
        pytest.param(lambda x: x.flatten(), id="method-flatten"),
        pytest.param(lambda x: torch.flatten(x), id="function-flatten"),
        pytest.param(torch.nn.Sequential(torch.nn.Flatten(0)), id="module-flatten"),
        pytest.param(lambda x: x.permute(1, 0), id="method-permute"),
        pytest.param(lambda x: torch.permute(x, (1, 0)), id="function-permute"),
        pytest.param(lambda x: x.unsqueeze(0), id="unsqueeze"),
        pytest.param(lambda x: x.transpose(0, 0), id="identity-transpose"),
        pytest.param(lambda x: x.fill_(4), id="method-write"),
    ],
)
def test_direct_import_declines_unmodeled_storage_effects(fn):
    x = _data()
    with pytest.raises(UnsupportedGraphError):
        fx_to_relax(torch.fx.symbolic_trace(fn), (x,))
    torch.testing.assert_close(x, _data())


def test_direct_import_does_not_expose_a_materialized_bmm_operand():
    x, y = torch.randn(2, 3, 4), torch.randn(2, 5, 4)
    product = torch.fx.symbolic_trace(lambda x, y: torch.bmm(x, y.transpose(1, 2)))
    fx_to_relax(product, (x, y))

    def expose(x, y):
        view = y.transpose(1, 2)
        return torch.bmm(x, view), view

    with pytest.raises(UnsupportedGraphError):
        fx_to_relax(torch.fx.symbolic_trace(expose), (x, y))


def test_unsafe_view_preserves_separate_version_counter(monkeypatch):
    def model(x):
        return aten._unsafe_view.default(x, [2, 3]), torch.relu(x)

    x, reference = _data(), _data()
    run = _cpu_backend(monkeypatch)(_trace(model, x), (x,))
    result, _ = run(x)
    expected, _ = model(reference)
    result.add_(1)
    expected.add_(1)
    assert result.data_ptr() == x.data_ptr()
    torch.testing.assert_close(x, reference)
    assert x._version == reference._version and result._version == expected._version


@pytest.mark.parametrize("require_view", [True, False])
def test_reprepare_keeps_inferred_shape_and_native_layout_rules(monkeypatch, require_view):
    def model(x):
        flat = x.view(2, -1) if require_view else x.reshape(2, -1)
        return flat, torch.relu(flat)

    x = _data()
    run = _cpu_backend(monkeypatch)(_trace(model, x), (x,))
    for current in (x, torch.arange(8.0).view(2, 4)):
        actual = run(current)
        torch.testing.assert_close(actual, model(current))
        assert actual[0].data_ptr() == current.data_ptr()
    (part,) = run.graph_report.partitions
    assert part.compiled_calls == 2 and part.kernel_count == 1
    noncontiguous = torch.arange(6.0).view(2, 3).t()
    if require_view:
        with pytest.raises(RuntimeError, match="view size"):
            run(noncontiguous)
    else:
        actual = run(noncontiguous)
        torch.testing.assert_close(actual, model(noncontiguous))
        assert actual[0].data_ptr() != noncontiguous.data_ptr()


def test_default_policy_skips_standalone_reshape(monkeypatch):
    x = _data()
    graph = torch.fx.symbolic_trace(lambda x: torch.reshape(x, (2, -1)))
    run = _cpu_backend(monkeypatch)(graph, (x,))
    assert not run.graph_report.partitions
    assert run(x).data_ptr() == x.data_ptr()


def test_default_policy_keeps_view_writes_native(monkeypatch):
    def model(x):
        x.view(2, -1).add_(1)
        return torch.relu(x)

    x, reference = _data(), _data()
    run = _cpu_backend(monkeypatch)(_trace(model, x), (x,))
    torch.testing.assert_close(run(x), model(reference))
    torch.testing.assert_close(x, reference)
    assert run.graph_report.partitions[0].compiled_calls == 1
    assert any("add_" in node.target for node in run.graph_report.native_nodes)


@pytest.mark.parametrize(
    "args, kwargs",
    [
        (([2, 3],), {"out": None}),
        (([2, 3],), {"size": [2, 3]}),
        (([3, 2],), {}),
        (([2, -1, -1],), {}),
        (([True, 6],), {}),
    ],
)
def test_view_rejects_unproven_call_even_with_dense_metadata(args, kwargs):
    gm = _trace(lambda x: aten.view.default(x, [2, 3]), _data())
    src, view, _ = gm.graph.nodes
    view.args, view.kwargs = (src, *args), kwargs
    with pytest.raises(UnsupportedGraphError):
        semantics.trace(gm, (_data(),))
    assert view.target is aten.view.default


def test_reshape_uses_example_value_without_requiring_metadata_storage_identity():
    gm = torch.fx.symbolic_trace(lambda x: x.view(2, -1))
    source, output, _ = gm.graph.nodes
    source.meta["example_value"] = torch.empty(2, 3, 4)
    output.meta["example_value"] = torch.empty(2, 12)
    assert semantics.trace(gm, (source.meta["example_value"],)).outputs.op == "view"
    x = torch.arange(24.0).view(2, 3, 4)
    assert gm(x).data_ptr() == x.data_ptr()


def test_public_import_preserves_views_of_dense_intermediates_without_metadata():
    def model(x):
        owner = torch.relu(x)
        return owner, owner.view(2, -1).reshape(6)

    x = _data()
    mod = fx_to_relax(torch.fx.symbolic_trace(model), (x,))
    runner = build_runner(mod, kernel_compiler=lambda *_: lambda x, out: out.copy_(x.relu()))
    owner, flat = runner(x)
    assert runner.kernel_count == 1 and flat.data_ptr() == owner.data_ptr()
    torch.testing.assert_close((owner, flat), model(x), check_stride=True)


def test_public_import_rejects_view_of_frozen_module_storage():
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    source = graph.get_attr("buf")
    source.meta["val"] = _data()
    view = graph.call_method("view", (source, 2, -1))
    graph.output((view, graph.call_function(torch.relu, (x,))))
    gm = torch.fx.GraphModule({"buf": _data()}, graph)
    with pytest.raises(UnsupportedGraphError, match="attribute"):
        fx_to_relax(gm, (_data(),))


def test_cached_input_view_rejects_changed_tensor_dispatch():
    x = _data()
    gm = torch.fx.symbolic_trace(lambda x: torch.reshape(x, (2, -1)))
    runner = build_runner(fx_to_relax(gm, (x,)), kernel_compiler=lambda *_: pytest.fail("Unexpected copy"))
    assert runner(x).data_ptr() == x.data_ptr()
    x.view = lambda *args: pytest.fail("A cached plan must not dispatch to a replacement view")
    with pytest.raises(ValueError, match="dispatch|overridden"):
        runner(x)


def test_input_view_rejects_tensor_subclass_before_reading_metadata():
    class CustomTensor(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            raise AssertionError(f"Unexpected tensor dispatch to {func}")

    x = _data()
    gm = torch.fx.symbolic_trace(lambda x: x.view(2, -1))
    runner = build_runner(fx_to_relax(gm, (x,)), kernel_compiler=lambda *_: lambda x, out: out.copy_(x.relu()))
    with pytest.raises(UnsupportedGraphError, match="dispatch|overridden"):
        runner(x.as_subclass(CustomTensor))


@pytest.mark.parametrize("target", [aten.view_copy.out, aten._unsafe_view.out, aten.view_copy.dtype_out])
def test_out_overloads_keep_explicit_destination(target):
    graph = torch.fx.Graph()
    x, out = graph.placeholder("x"), graph.placeholder("out")
    arg = torch.float32 if target is aten.view_copy.dtype_out else [3, 2]
    result = graph.call_function(target, (x, arg), {"out": out})
    graph.output(result)
    gm = torch.fx.GraphModule({}, graph)
    x.meta["val"], result.meta["val"] = _data(), _data()
    assert all(semantics.partition(gm, (_data(), _data())).values())
    assert result.target is target and result.kwargs["out"] is out
    with pytest.raises(UnsupportedGraphError, match="output buffer"):
        fx_to_relax(gm, (_data(), _data()))
