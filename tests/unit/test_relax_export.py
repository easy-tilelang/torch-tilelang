"""The static exporter can expose more pure math than the online backend."""

import pytest
import torch
from torch.nn import functional as F

from tilelang import tvm
from torch_tilelang import UnsupportedGraphError, build_runner, fx_to_relax, semantics


@pytest.mark.parametrize(
    "shape,affine,bias",
    [((4,), True, True), ((2, 2), False, False), ((4,), True, False)],
)
@torch.no_grad()
def test_layer_norm_export_centers_before_squaring(shape, affine, bias):
    layer = torch.nn.LayerNorm(shape, elementwise_affine=affine, bias=bias)
    if affine:
        layer.weight.copy_(torch.tensor([1.0, -0.5, 0.25, 2.0]))
    if bias:
        layer.bias.copy_(torch.tensor([0.25, 0.5, -0.25, 1.0]))
    gm = torch.fx.symbolic_trace(torch.nn.Sequential(layer))
    x = torch.tensor([[64.0, 64.001, 64.002, 64.003], [99999.0, 100000.0, 100001.0, 100002.0]]).reshape(2, *shape)
    warmup = torch.ones_like(x)

    def compiler(fn, _):
        module = tvm.compile(fn, target="c")
        kernel = module[str(fn.attrs["global_symbol"])]
        return lambda *args: kernel(*(tvm.runtime.from_dlpack(t) for t in args))

    runner = build_runner(fx_to_relax(gm, (warmup,)), kernel_compiler=compiler)
    for data in (warmup, x):
        torch.testing.assert_close(runner(data), gm(data))


@pytest.mark.parametrize("child", [True, False], ids=["call-module", "get-attr"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_export_snapshots_linear_parameters_without_changing_signature(child, dtype):
    layer = torch.nn.Linear(4, 3, bias=child, dtype=dtype)
    gm = torch.fx.symbolic_trace(torch.nn.Sequential(layer) if child else layer)
    x = torch.randn(2, 4, dtype=dtype)
    with torch.no_grad():
        expected = [gm(a) for a in (x, -x)]
        mod = fx_to_relax(gm, (x,))
        layer.weight.zero_()
        if child:
            layer.bias.fill_(123)

    def compiler(fn, _):
        assert fn.attrs["tl.operation"] == "mm"
        return lambda *args: args[-1].copy_(F.linear(*args[:-1]))

    run = build_runner(mod, kernel_compiler=compiler)
    assert len(run.input_specs) == 1 and len(run.constants) == 1 + child
    for a, want in zip((x, -x), expected, strict=True):
        torch.testing.assert_close(run(a), want)


def test_export_reuses_buffer_snapshot_and_preserves_online_boundaries():
    class Bias(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("bias", torch.arange(4.0))
            self.activation = torch.nn.Sequential(torch.nn.ReLU6(), torch.nn.Tanh())

        def forward(self, x):
            return self.activation(x + self.bias) + self.bias

    gm = torch.fx.symbolic_trace(Bias())
    x = torch.randn(2, 4)
    expected = gm(x)
    reasons = semantics.partition(gm, (x,))
    assert [n.target for n, reason in reasons.items() if reason] == ["activation.0", "activation.1"]
    mod = fx_to_relax(gm, (x,))
    gm.bias.add_(10)
    with pytest.raises(UnsupportedGraphError, match="kernel_compiler"):
        build_runner(mod)

    def compiler(fn, _):
        op = {"add": torch.add, "relu6": F.relu6, "relax": torch.tanh}[str(fn.attrs["tl.operation"])]
        return lambda *args: args[-1].copy_(op(*args[:-1]))

    run = build_runner(mod, kernel_compiler=compiler)
    assert len(run.constants) == 1
    torch.testing.assert_close(run(x), expected)


@pytest.mark.parametrize("module", [torch.nn.LeakyReLU(inplace=True), torch.nn.Hardtanh(inplace=True), torch.nn.ReLU6(inplace=True)])
def test_export_rejects_inplace_module(module):
    gm = torch.fx.symbolic_trace(torch.nn.Sequential(module))
    with pytest.raises(UnsupportedGraphError, match="in-place|out-of-place"):
        fx_to_relax(gm, (torch.randn(2, 4),))


def test_export_requires_actual_parameter_values_and_plain_modules():
    gm = torch.fx.symbolic_trace(torch.nn.Sequential(torch.nn.Linear(4, 3, device="meta")))
    with pytest.raises(UnsupportedGraphError, match="concrete"):
        fx_to_relax(gm, (torch.empty(2, 4, device="meta"),))
    gm = torch.fx.symbolic_trace(torch.nn.Sequential(torch.nn.LeakyReLU()))
    with gm.get_submodule("0").register_forward_hook(lambda *_: pytest.fail("unexpected hook call")):
        with pytest.raises(UnsupportedGraphError, match="hook"):
            fx_to_relax(gm, (torch.randn(2, 4),))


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


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_layout_dependent_column_export_requires_target_device(device):
    x = torch.empty((2, 32, 4), device=device, dtype=torch.float32)
    with pytest.raises(UnsupportedGraphError, match="NPU example input"):
        fx_to_relax(torch.fx.symbolic_trace(lambda a: a.sum(1)), (x,))


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_long_column_export_uses_static_schedule(device):
    x = torch.empty((2, 1025, 4), device=device, dtype=torch.float32)
    mod = fx_to_relax(torch.fx.symbolic_trace(lambda a: a.sum(1)), (x,))
    assert any(isinstance(fn, tvm.tirx.PrimFunc) and fn.attrs.get("tl.graph_schedule") == "column_reduce" for fn in mod.functions.values())
