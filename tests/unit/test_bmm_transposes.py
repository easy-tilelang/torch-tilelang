"""Compare transpose rewrites with the original, independently executed Torch graph."""

import pytest
import torch

from tests.unit._helpers import _cpu_backend, _trace
from torch_tilelang import UnsupportedGraphError, semantics


def _rewrite(fn, *args):
    gm = _trace(fn, *args)
    before = str(gm.graph)
    assert any(semantics.partition(gm, args).values())
    assert str(gm.graph) == before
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


@pytest.mark.parametrize(
    "model",
    [
        pytest.param(lambda x, y: torch.bmm(input=x, mat2=torch.transpose(input=y, dim0=-1, dim1=1)), id="keyword"),
        pytest.param(lambda x, y: x.bmm(y.transpose(-2, 2)), id="method"),
        pytest.param(lambda x, y: torch.ops.aten.bmm.default(mat2=torch.ops.aten.transpose.int(self=y, dim0=1, dim1=2), self=x), id="aten"),
    ],
)
def test_adjacent_bmm_rhs_folds_without_copy(model):
    x, y = torch.randn(2, 3, 4), torch.randn(2, 5, 4)
    gm = _trace(model, x, y)
    graph = semantics.trace(gm, (x, y))
    assert graph.outputs.op == "bmm" and graph.outputs.attrs == (True,)
    assert graph.outputs.parents == graph.inputs
    torch.testing.assert_close(gm(x, y), model(x, y))


@pytest.mark.parametrize("dims", [(1, 2), (-1, -2)])
def test_default_policy_folds_both_axis_spellings(monkeypatch, dims):
    def model(x, y):
        return torch.bmm(x, y.transpose(*dims))

    def compiler(func, _config):
        assert "bmm" in str(func.attrs["global_symbol"])
        return lambda x, y, out: torch.bmm(x, y.transpose(1, 2), out=out)

    x, y = torch.randn(2, 3, 16), torch.randn(2, 5, 16)
    backend = _cpu_backend(monkeypatch, compiler=compiler)
    run = backend(torch.fx.symbolic_trace(model), (x, y))
    for current in (y, y + 1):
        torch.testing.assert_close(run(x, current), model(x, current))
    (part,) = run.graph_report.partitions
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
    assert actual[0].data_ptr() == x.data_ptr()
    assert any("transpose" in node.target for node in run.graph_report.native_nodes)


def test_adjacent_bmm_lhs_keeps_native_layout():
    def model(x, y):
        return torch.bmm(torch.transpose(x, 1, 2), y)

    x, y = torch.randn(2, 4, 3), torch.randn(2, 4, 5)
    gm = _rewrite(model, x, y)
    assert next(iter(semantics.partition(gm, (x, y)).values()))
    torch.testing.assert_close(gm(x, y), model(x, y))


@pytest.mark.parametrize(
    "model",
    [
        pytest.param(lambda x, y: torch.bmm(torch.transpose(x, 1, 2), y.sin()), id="native-boundary"),
        pytest.param(lambda x, y: torch.bmm(x, torch.transpose(y, 0, 2)), id="batch-axis"),
        pytest.param(lambda x, y: torch.matmul(x, torch.transpose(y, 1, 2)), id="native-rank-three-matmul"),
    ],
)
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
    gm = _trace(lambda x, y: torch.bmm(x, torch.transpose(y, 1, 2)), torch.randn(2, 3, 4), torch.randn(2, 5, 4))
    bmm = next(n for n in gm.graph.nodes if n.target is torch.bmm)
    bmm.kwargs = extra
    original = str(gm.graph)
    args = torch.randn(2, 3, 4), torch.randn(2, 5, 4)
    assert all(semantics.partition(gm, args).values())
    with pytest.raises(UnsupportedGraphError):
        semantics.trace(gm, args)
    assert str(gm.graph) == original


def test_custom_bmm_receiver_cannot_be_replaced_by_torch_bmm():
    class Receiver:
        def bmm(self, rhs):
            return rhs

    gm = torch.fx.symbolic_trace(lambda x, y: x.bmm(torch.transpose(y, dim0=1, dim1=2)))
    x, y = Receiver(), torch.randn(2, 5, 4)
    lhs, rhs, swap, _, _ = gm.graph.nodes
    lhs.meta["val"], rhs.meta["val"], swap.meta["val"] = x, y, y.transpose(1, 2)
    assert all(semantics.partition(gm, (x, y)).values())
    result = gm(x, y)
    torch.testing.assert_close(result, y.transpose(1, 2), check_stride=True)
    assert result.data_ptr() == y.data_ptr()


@pytest.mark.parametrize(
    "multiply",
    [
        lambda a, b: a.transpose(1, 2).bmm(b),
        lambda a, b: torch.bmm(torch.transpose(a, -1, -2), b),
        lambda a, b: torch.ops.aten.bmm.default(torch.ops.aten.transpose.int(a, 1, 2), b),
    ],
    ids=["method", "functional", "aten"],
)
def test_native_bmm_propagates_fresh_output_to_dtype_sensitive_consumer(multiply):
    gm = torch.fx.symbolic_trace(lambda a, b: torch.nn.functional.gelu(multiply(a, b)))
    args = torch.randn(2, 4, 3, dtype=torch.bfloat16), torch.randn(2, 4, 5, dtype=torch.bfloat16)
    transpose, product, activation = semantics.partition(gm, args).values()
    assert transpose and product and activation is None


def test_intervening_write_keeps_native_bmm_outside_compiled_activation(monkeypatch):
    def fn(a, b):
        rhs = torch.transpose(b, 1, 2)
        b.add_(1)
        return torch.bmm(a, rhs).relu()

    a, b = torch.randn(3, 5, 7), torch.randn(3, 4, 7)
    reference = b.clone()
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(fn), (a, b))
    for _ in range(2):
        torch.testing.assert_close(run(a, b), fn(a, reference))
        torch.testing.assert_close(b, reference)
    (part,) = run.graph_report.partitions
    assert part.targets == ("relu",) and part.compiled_calls == 2 and not part.fallback_calls
