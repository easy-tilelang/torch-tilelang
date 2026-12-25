"""The static exporter can expose more pure math than the online backend."""

import pytest
import torch
from torch.nn import functional as F

from torch_tilelang import UnsupportedGraphError, build_runner, fx_to_relax, semantics


def test_offline_math_keeps_views_and_online_boundaries():
    x = torch.randn(3, 7)
    gm = torch.fx.symbolic_trace(lambda x: (torch.sin(x).relu().cos().reshape(-1), x.t()))
    reasons = semantics.partition(gm, (x,))
    assert [n.target for n, reason in reasons.items() if reason is None] == ["relu"]
    kernels = iter([torch.sin, torch.relu, torch.cos])

    def compiler(func, _):
        op = next(kernels)
        assert func.attrs["tl.operation"] == ("relu" if op is torch.relu else "relax")
        return lambda src, dst: dst.copy_(op(src))

    run = build_runner(fx_to_relax(gm, (x,)), kernel_compiler=compiler)
    assert run.kernel_count == 3
    result = run(x)
    torch.testing.assert_close(result, gm(x), check_stride=True)
    assert result[1].data_ptr() == x.data_ptr()
    with pytest.raises(UnsupportedGraphError):
        run(torch.randn(4, 7)[1:])


def test_repeated_operands_keep_their_abi_positions():
    x = torch.randn(3, 5)
    gm = torch.fx.symbolic_trace(lambda x: torch.stack([x, x], dim=1))

    def kernel(a, b, out):
        assert a is b
        torch.stack((a, b), dim=1, out=out)

    run = build_runner(fx_to_relax(gm, (x,)), kernel_compiler=lambda *_: kernel)
    torch.testing.assert_close(run(x), gm(x))


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: (x.std(-1), x.var(0, correction=0), torch.norm(x, dim=1, keepdim=True)),
        lambda x: (x.argmax(0), torch.argmin(x, -1), x.prod(-1)),
        lambda x: (F.layer_norm(x, (7,)), F.pad(x, (1, 2)), F.softplus(x), x.log_softmax(-1)),
    ],
)
def test_exported_math_has_the_expected_tensor_abi(fn):
    x = torch.rand(3, 7)
    mod = fx_to_relax(torch.fx.symbolic_trace(fn), (x,))
    run = build_runner(mod, kernel_compiler=lambda *_: lambda *args: None)
    outputs = run.program.graph.outputs
    assert [(v.spec.shape, v.spec.torch_dtype) for v in outputs] == [(y.shape, y.dtype) for y in fn(x)]


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: x.sin_(),
        lambda x: torch.sin(x, out=x),
        lambda x: torch.sin(x.t()),
        lambda x: F.gelu(x.sin()),
        lambda x: x.sin() ** 3,
    ],
)
def test_offline_math_preserves_native_restrictions(fn):
    with pytest.raises(UnsupportedGraphError):
        fx_to_relax(torch.fx.symbolic_trace(fn), (torch.rand(3, 7),))


def test_function_name_does_not_authorize_export():
    def sin(x):
        pytest.fail("must not execute the target")

    graph = torch.fx.Graph()
    graph.output(graph.call_function(sin, (graph.placeholder("x"),)))
    with pytest.raises(UnsupportedGraphError):
        fx_to_relax(torch.fx.GraphModule({}, graph), (torch.rand(3, 7),))


def test_unscheduled_export_requires_a_compiler_before_any_launch():
    x = torch.randn(3, 7)
    gm = torch.fx.symbolic_trace(lambda x: x.relu().sin())
    with pytest.raises(UnsupportedGraphError, match="kernel_compiler"):
        build_runner(fx_to_relax(gm, (x,)))


def test_matmul_option_does_not_change_other_export_rules():
    x = torch.randn(3, 7)
    gm = torch.fx.symbolic_trace(lambda x: x.abs().sin())
    mod = fx_to_relax(gm, (x,), matrix_matmul_only=True)
    runner = build_runner(mod, kernel_compiler=lambda *_: lambda *args: None)
    assert runner.kernel_count == 2


def test_output_reductions_follow_multi_step_dependencies():
    def compute(x, y, ids, offsets):
        bag = F.embedding_bag(ids, x, offsets, mode="sum")
        return x.sin(), x.std(-1), y.argmax(-1), torch.mm(x, y).relu(), bag + 1

    args = (torch.rand(4, 7), torch.rand(7, 4), torch.tensor([0, 1]), torch.tensor([0]))
    mod = fx_to_relax(torch.fx.symbolic_trace(compute), args)
    runner = build_runner(mod, kernel_compiler=lambda *_: lambda *args: None)
    assert runner.output_reductions == (False, True, True, True, True)
