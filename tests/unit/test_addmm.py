"""Torch addmm boundaries, including writes observable after the call returns."""

import pytest
import torch

from tests.unit._helpers import _cpu_backend, _trace
from torch_tilelang import UnsupportedGraphError, build_runner, fx_to_relax


def _inputs(shape=(2, 3), dtype=torch.float32):
    return torch.full(shape, 2.0, dtype=dtype), torch.arange(-4, 4, dtype=dtype).view(2, 4), torch.arange(12, dtype=dtype).view(4, 3)


def _compile(monkeypatch, model, inputs):
    gm = _trace(model, *inputs)
    return _cpu_backend(monkeypatch)(gm, inputs)


@pytest.mark.parametrize(
    "op, shape",
    [
        (lambda b, x, w: torch.addmm(b, x, w, alpha=0, beta=1), (2, 3)),
        (lambda b, x, w: b.addmm(x, w, alpha=-0.0), (2, 3)),
        (lambda b, x, w: torch.ops.aten.addmm.default(b, x, w, alpha=0), (3,)),
        (lambda b, x, w: torch.addmm(b, mat2=w, mat1=x, alpha=0, beta=2), (2, 1)),
        (lambda b, x, w: torch.addmm(b, x, w, alpha=0, beta=0), (3,)),
    ],
)
def test_zero_alpha_keeps_torch_storage_and_broadcast(monkeypatch, op, shape):
    def model(b, x, w):
        return op(b, x, w), torch.relu(x)

    inputs = _inputs(shape)
    run = _compile(monkeypatch, model, inputs)
    bias = inputs[0]
    for _ in range(2):
        bias.add_(1)
        reference = tuple(v.clone() for v in inputs)
        expected = model(*reference)
        result = run(*inputs)
        torch.testing.assert_close(result, expected, check_stride=True)
        result[0].add_(1)
        torch.testing.assert_close(bias, reference[0])
        assert result[0].untyped_storage().data_ptr() != bias.untyped_storage().data_ptr()
    (part,) = run.graph_report.partitions
    assert part.compiled_calls == 2 and not part.fallback_calls and part.kernel_count == 1
    (native,) = run.graph_report.native_nodes
    assert "addmm" in native.name
    with pytest.raises(UnsupportedGraphError, match="addmm"):
        fx_to_relax(torch.fx.symbolic_trace(model), inputs)


def test_addmm_keyword_and_repeated_operands_compile(monkeypatch):
    def model(b, x, w):
        return (
            torch.addmm(mat2=w, input=b, mat1=x),
            b.addmm(mat2=w, mat1=x),
            torch.ops.aten.addmm.default(mat2=w, mat1=x, self=b),
            torch.addmm(x, x, x),
        )

    x = torch.arange(16.0).view(4, 4)
    inputs = torch.arange(3.0), x, torch.arange(12.0).view(4, 3)
    run = _compile(monkeypatch, model, inputs)
    actual = run(*inputs)
    torch.testing.assert_close(actual, model(*inputs), check_stride=True)
    actual[-1].add_(1)
    torch.testing.assert_close(x, torch.arange(16.0).view(4, 4))
    assert not run.graph_report.native_nodes
    (part,) = run.graph_report.partitions
    assert part.compiled_calls == 1 and not part.fallback_calls


@pytest.mark.parametrize("alpha,beta", [(1e-7, 0), (1, 1e-7), (-0.5, 2)])
def test_addmm_scaled_calls_stay_native(monkeypatch, alpha, beta):
    def model(b, x, w):
        return torch.addmm(b, mat2=w, mat1=x, alpha=alpha, beta=beta), torch.relu(x)

    inputs = _inputs((3,))
    run = _compile(monkeypatch, model, inputs)
    torch.testing.assert_close(run(*inputs), model(*inputs))
    (native,) = run.graph_report.native_nodes
    assert "alpha=1" in native.reason
    with pytest.raises(UnsupportedGraphError, match="alpha=1"):
        fx_to_relax(torch.fx.symbolic_trace(model), inputs)


@pytest.mark.parametrize("shape", [(), (3,), (2, 1), (1, 3), (2, 3)])
@pytest.mark.parametrize("beta", [0, 1])
def test_addmm_direct_import_checks_bias_even_when_not_read(shape, beta):
    def model(b, x, w):
        return torch.addmm(b, x, w, beta=beta)

    inputs = _inputs(shape)
    if not beta:
        inputs[0].fill_(float("nan"))
    gm = torch.fx.symbolic_trace(model)
    original = str(gm.graph)

    def compiler(func, config):
        def run(*args):
            a, b, *rest = args
            assert len(rest) == 1 + beta
            out = rest[-1]
            out.copy_(torch.addmm(rest[0], a, b) if beta else a @ b)

        return run

    runner = build_runner(fx_to_relax(gm, inputs), kernel_compiler=compiler)
    assert runner.kernel_count == 1
    torch.testing.assert_close(runner(*inputs), model(*inputs), check_stride=True)
    assert str(gm.graph) == original


@pytest.mark.parametrize("beta", [0, 1])
def test_addmm_rejects_invalid_bias_shape(beta):
    gm = torch.fx.symbolic_trace(lambda b, x, w: torch.addmm(b, x, w, beta=beta))
    with pytest.raises(UnsupportedGraphError, match="broadcast"):
        fx_to_relax(gm, _inputs((2, 4)))


def test_addmm_zero_beta_still_validates_operands():
    gm = torch.fx.symbolic_trace(lambda b, x, w: torch.addmm(b, x, w, beta=0))
    bias, x, w = _inputs()
    with pytest.raises(UnsupportedGraphError, match="float32"):
        fx_to_relax(gm, (bias.half(), x, w))
    with pytest.raises(UnsupportedGraphError, match="contraction"):
        fx_to_relax(gm, (bias, x, torch.ones(5, 3)))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("beta", [0, 1])
def test_addmm_preserves_low_precision_output(monkeypatch, dtype, beta):
    def model(b, x, w):
        return b.addmm(x, w, beta=beta), torch.relu(x)

    inputs = _inputs(dtype=dtype)
    run = _compile(monkeypatch, model, inputs)
    torch.testing.assert_close(run(*inputs), model(*inputs))
    (native,) = run.graph_report.native_nodes
    assert "addmm" in native.name
    with pytest.raises(UnsupportedGraphError, match="float32"):
        fx_to_relax(torch.fx.symbolic_trace(model), inputs)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_bias_without_metadata_keeps_valid_neighbors(monkeypatch, dtype):
    inputs = _inputs(dtype=dtype)
    gm = torch.fx.symbolic_trace(lambda b, x, w: torch.addmm(b.abs(), x, w).relu())
    run = _cpu_backend(monkeypatch)(gm, inputs)
    torch.testing.assert_close(run(*inputs), gm(*inputs))
    (part,) = run.graph_report.partitions
    assert part.compiled_calls == 1 and part.fallback_calls == 0
    assert ("addmm" in part.node_names) == (dtype == torch.float32)
    assert "relu" in part.node_names


@pytest.mark.parametrize("op", [torch.addmm, torch.ops.aten.addmm.out])
def test_addmm_out_preserves_destination(monkeypatch, op):
    def model(b, x, w, buf):
        return op(b, x, w, out=buf), torch.relu(x)

    inputs = (*_inputs(), torch.full((2, 3), -99.0))
    run = _compile(monkeypatch, model, inputs)
    reference = tuple(v.clone() for v in inputs)
    actual = run(*inputs)
    torch.testing.assert_close(actual, model(*reference))
    assert actual[0].data_ptr() == inputs[-1].data_ptr()
    torch.testing.assert_close(inputs[-1], reference[-1])
    with pytest.raises(UnsupportedGraphError, match="output buffer"):
        fx_to_relax(torch.fx.symbolic_trace(model), inputs)


@pytest.mark.parametrize(
    "args, kwargs",
    [
        ((), {"mat2": None}),
        ((), {"unknown": 1}),
        ((), {"out_dtype": torch.float32}),
        ((torch.float32,), {}),
        ((), {"alpha": float("inf")}),
        ((), {"beta": 1e-50}),
    ],
)
def test_addmm_rejects_unproven_arguments(args, kwargs):
    gm = torch.fx.symbolic_trace(lambda b, x, w: torch.addmm(b, x, w))
    *_, call, _ = gm.graph.nodes
    call.args, call.kwargs = (*call.args, *args), kwargs
    with pytest.raises(UnsupportedGraphError, match="addmm"):
        fx_to_relax(gm, _inputs())


def test_addmm_never_reads_dynamic_scales_during_conversion():
    gm = torch.fx.symbolic_trace(lambda b, x, w: torch.addmm(b, x, w))
    bias, _, _, call, _ = gm.graph.nodes
    call.kwargs = {"alpha": bias}
    with pytest.raises(UnsupportedGraphError, match="addmm"):
        fx_to_relax(gm, _inputs(()))


def test_addmm_rejects_replaced_method(monkeypatch):
    def model(b, x, w):
        return b.addmm(x, w), torch.relu(x)

    inputs = _inputs()
    inputs[0].addmm = lambda x, w: inputs[0]
    run = _compile(monkeypatch, model, inputs)
    assert run(*inputs)[0] is inputs[0]
    with pytest.raises(UnsupportedGraphError, match="standard Tensor.addmm"):
        fx_to_relax(torch.fx.symbolic_trace(model), inputs)
