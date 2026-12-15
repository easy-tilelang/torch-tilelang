"""Compare transpose rewrites with the original, independently executed Torch graph."""

import pytest
import torch
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from tests.unit.test_runtime import _cpu_backend
from torch_tilelang import GraphConfig
from torch_tilelang.fx_views import rewrite_bmm_transposes
from torch_tilelang.fx_ops import bmm_nt, transpose_contiguous


def _rewrite(fn, *args):
    # Keep Python targets intact. make_fx would normalize them to ATen overloads.
    gm = torch.fx.symbolic_trace(fn)
    FakeTensorProp(gm).propagate(*args)
    rewrite_bmm_transposes(gm, {})
    return gm


@pytest.mark.parametrize("product", [torch.bmm, torch.matmul])
def test_view_observes_intervening_write(product):
    def model(x, y):
        t = torch.transpose(y, 1, 2)
        y.add_(1)
        return product(x, t)

    x, y = torch.ones(1, 1, 2), torch.zeros(1, 2, 2)
    reference = y.clone()
    gm = _rewrite(model, x, y)
    for _ in range(2):
        torch.testing.assert_close(gm(x, y), model(x, reference))
        torch.testing.assert_close(y, reference)


@pytest.mark.parametrize("product", [torch.bmm, torch.matmul])
def test_transpose_used_as_output_keeps_writes_and_storage(product):
    def model(x, y):
        return product(x, x, out=torch.transpose(y, 1, 2))

    x, y = torch.arange(4.0).view(1, 2, 2), torch.zeros(1, 2, 2)
    reference = y.clone()
    result = _rewrite(model, x, y)(x, y)
    torch.testing.assert_close(result, model(x, reference), check_stride=True)
    torch.testing.assert_close(y, reference)
    assert result.data_ptr() == y.data_ptr()


@pytest.mark.parametrize("model", [
    pytest.param(lambda x, y: torch.bmm(input=x, mat2=torch.transpose(input=y, dim0=-1, dim1=1)), id="keyword"),
    pytest.param(lambda x, y: x.bmm(y.transpose(-2, 2)), id="method"),
    pytest.param(lambda x, y: torch.ops.aten.bmm.default(
        mat2=torch.ops.aten.transpose.int(self=y, dim0=1, dim1=2), self=x), id="aten"),
])
def test_adjacent_bmm_rhs_folds_without_copy(model):
    x, y = torch.randn(2, 3, 4), torch.randn(2, 5, 4)
    gm = _rewrite(model, x, y)
    assert [n.target for n in gm.graph.nodes if n.op.startswith("call_")] == [bmm_nt]
    torch.testing.assert_close(gm(x, y), model(x, y))


@pytest.mark.parametrize("dims", [(1, 2), (-1, -2)])
def test_default_policy_folds_both_axis_spellings(monkeypatch, dims):
    def model(x, y):
        return torch.bmm(x, y.transpose(*dims))

    def compiler(func, _config):
        assert "bmm_nt" in str(func.attrs["global_symbol"])
        return lambda x, y, out: torch.bmm(x, y.transpose(1, 2), out=out)

    x, y = torch.randn(2, 3, 16), torch.randn(2, 5, 16)
    backend = _cpu_backend(monkeypatch, config=GraphConfig(strict=True), compiler=compiler)
    run = backend(torch.fx.symbolic_trace(model), (x, y))
    for current in (y, y + 1):
        torch.testing.assert_close(run(x, current), model(x, current))
    part, = run.graph_report.partitions
    assert part.kernel_count == 1 and part.compiled_calls == 2


@pytest.mark.parametrize("dims", [(1, 2), (-1, -2)])
def test_default_policy_preserves_shared_rank_three_view(monkeypatch, dims):
    def model(x):
        t = x.transpose(*dims)
        return t, torch.bmm(x, t)

    x = torch.randn(2, 3, 16)
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(model), (x,))
    actual = run(x)
    torch.testing.assert_close(actual, model(x), check_stride=True)
    assert actual[0].data_ptr() == x.data_ptr() and not run.graph_report.partitions


def test_adjacent_bmm_lhs_can_still_be_materialized():
    def model(x, y):
        return torch.bmm(torch.transpose(x, 1, 2), y)

    x, y = torch.randn(2, 4, 3), torch.randn(2, 4, 5)
    gm = _rewrite(model, x, y)
    assert [n.target for n in gm.graph.nodes if n.op == "call_function"] == [transpose_contiguous, torch.bmm]
    torch.testing.assert_close(gm(x, y), model(x, y))


@pytest.mark.parametrize("model", [
    pytest.param(lambda x, y: torch.bmm(torch.transpose(x, 1, 2), y.sin()), id="native-boundary"),
    pytest.param(lambda x, y: torch.bmm(x, torch.transpose(y, 0, 2)), id="batch-axis"),
    pytest.param(lambda x, y: torch.matmul(x, torch.transpose(y, 1, 2)), id="native-rank-three-matmul"),
])
def test_unproven_transpose_stays_native(model):
    x, y = torch.randn(3, 3, 3), torch.randn(3, 3, 3)
    gm = _rewrite(model, x, y)
    assert any(n.target is torch.transpose for n in gm.graph.nodes)
    torch.testing.assert_close(gm(x, y), model(x, y))


def test_adjacent_bmm_with_output_buffer_preserves_original_call():
    def model(x, y, buf):
        return torch.bmm(x, torch.transpose(y, 1, 2), out=buf)

    x, y, buf = torch.randn(2, 3, 4), torch.randn(2, 5, 4), torch.empty(2, 3, 5)
    gm = _rewrite(model, x, y, buf)
    assert any(n.target is torch.transpose for n in gm.graph.nodes)
    result = gm(x, y, buf)
    assert result is buf
    torch.testing.assert_close(result, model(x, y, torch.empty_like(buf)))


@pytest.mark.parametrize("extra", [{"out_dtype": torch.float32}, {"unknown": True}, {"mat2": None}])
def test_bmm_rewrite_never_discards_extra_or_duplicate_arguments(extra):
    gm = torch.fx.symbolic_trace(lambda x, y: torch.bmm(x, torch.transpose(y, 1, 2)))
    FakeTensorProp(gm).propagate(torch.randn(2, 3, 4), torch.randn(2, 5, 4))
    bmm = next(n for n in gm.graph.nodes if n.target is torch.bmm)
    bmm.kwargs = extra
    original = str(gm.graph)
    rewrite_bmm_transposes(gm, {})
    assert str(gm.graph) == original


def test_custom_bmm_receiver_cannot_be_replaced_by_torch_bmm():
    class Receiver:
        def bmm(self, rhs):
            return rhs

    gm = torch.fx.symbolic_trace(lambda x, y: x.bmm(torch.transpose(y, dim0=1, dim1=2)))
    x, y = Receiver(), torch.randn(2, 5, 4)
    lhs, rhs, swap, _, _ = gm.graph.nodes
    lhs.meta["val"], rhs.meta["val"], swap.meta["val"] = x, y, y.transpose(1, 2)
    rewrite_bmm_transposes(gm, {})
    result = gm(x, y)
    torch.testing.assert_close(result, y.transpose(1, 2), check_stride=True)
    assert result.data_ptr() == y.data_ptr()
