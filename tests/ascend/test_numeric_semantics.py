"""Check rounding boundaries and signed zeros after the first graph call."""

import pytest
import torch

import tilelang.testing
from torch_tilelang import build_runner, fx_to_relax
from torch_tilelang.fusion import make_fusion_candidate, validate_runner
from tests.ascend._targets import runtime_targets
from torch_tilelang import GraphConfig
from tests.ascend._helpers import _assert_exact_values, _capture_backend


def _check_fused_fp32(fn, inputs, target):
    # Exercise the single-kernel candidate even if timing would select the baseline.
    gm = torch.fx.symbolic_trace(fn)
    warm = tuple(torch.ones_like(x) for x in inputs)
    mod = make_fusion_candidate(fx_to_relax(gm, warm))
    runner = build_runner(mod, GraphConfig(target=target))
    assert runner.kernel_count == 1
    validate_runner(runner, gm, warm)
    _assert_exact_values(runner(*inputs), gm(*inputs))


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("fn,size", [
    pytest.param(lambda x, y: (x + y) - y, 8, id="rounded-sum"),
    pytest.param(lambda x, y: y - (x + y), 7, id="rounded-subtrahend"),
    pytest.param(lambda x, y: x * y - x * y, 8, id="nonfinite-difference"),
])
def test_fused_fp32_subtraction_after_warmup(fn, size, target):
    values = [2**25, -(2**25), float("inf"), -float("inf"), float("nan"), 1, 2, 3]
    y = torch.tensor(values[:size], dtype=torch.float32, device="npu")
    _check_fused_fp32(fn, (torch.ones_like(y), y), target)


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("fn,offset", [
    pytest.param(lambda x, y, z: (x * y + z).sqrt(), -1, id="multiply-add"),
    pytest.param(lambda x, y, z: z - x * y, 1, id="subtract-product"),
])
def test_fused_fp32_product_rounds_before_addition(fn, offset, target):
    # The unrounded product is 1 - 2**-46, which rounds to exactly 1 in FP32.
    delta = 2**-23
    inputs = tuple(torch.full((8,), v, dtype=torch.float32, device="npu") for v in (1 + delta, 1 - delta, offset))
    _check_fused_fp32(fn, inputs, target)


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("fused", [False, True], ids=["sqrt", "divide-by-sqrt"])
def test_fp32_sqrt_subnormal_after_warmup(target, fused):
    # Construct the subnormal on CPU so device-side initialization cannot flush it.
    x = torch.full((7, 65), 1e-40, dtype=torch.float32).npu()
    inputs = (x, torch.ones_like(x)) if fused else (x,)
    gm = torch.fx.symbolic_trace((lambda x, y: y / torch.sqrt(x)) if fused else (lambda x: torch.sqrt(x)))
    warm = tuple(torch.ones_like(value) for value in inputs)
    mod = fx_to_relax(gm, warm)
    runner = build_runner(make_fusion_candidate(mod) if fused else mod, GraphConfig(target=target))
    assert runner.kernel_count == 1
    validate_runner(runner, gm, warm)
    expected, actual = gm(*inputs).cpu(), runner(*inputs).cpu()
    assert torch.isfinite(expected).all() and (expected > 0).all()
    torch.testing.assert_close(actual, expected, atol=0, rtol=1e-6)


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_zero_dimensional_tensor_keeps_eager_rounding(target, dtype):
    def model(x, scale):
        return (
            (x + scale).float() - x.float(),
            (scale + x).float(),
            (x - scale).float(),
            (scale - x).float(),
            (x * scale).float(),
            (scale * x).float(),
            (scale / x).float(),
            (x / scale).float(),
        )

    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target=target))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    x = torch.ones(16, dtype=dtype, device="npu")
    s = torch.ones((), dtype=torch.float32, device="npu")
    # The initial values agree under both promotion rules. The later values
    # expose both a missing result cast and premature narrowing of the scalar.
    batches = ((x, s), (x, s * 0.001), (x * 123, s * 1.0435), (x * -65504, s * 65536))
    for inputs in batches:
        for actual, expected in zip(compiled(*inputs), model(*inputs), strict=True):
            _assert_exact_values(actual, expected)
    report, = reports
    assert not report.native_nodes and report.partitions
    assert all(part.compiled_calls == len(batches) and not part.fallback_calls for part in report.partitions)


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("sample_device", ["cpu", "meta"])
def test_offline_mixed_scalar_rounding_runs_on_npu(target, sample_device):
    gm = torch.fx.symbolic_trace(lambda x, s: x + s)
    examples = (torch.ones((5, 7), dtype=torch.float16, device=sample_device).t(), torch.ones((), device=sample_device))
    runner = build_runner(fx_to_relax(gm, examples), GraphConfig(target=target))
    x = torch.full((5, 7), -65504, dtype=torch.float16, device="npu").t()
    scalar = torch.tensor(65536.0, device="npu")
    expected = gm(x, scalar)
    assert (expected.cpu() == 32).all()
    torch.testing.assert_close(runner(x, scalar), expected, rtol=0, atol=0, check_stride=True)


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_relu_preserves_ascend_signed_zero_after_warmup(target, dtype):
    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target=target))
    compiled = torch.compile(torch.relu, backend=backend, fullgraph=True, dynamic=False)
    values = torch.tensor([-0.0, 0.0, -1.0, 1.0, float("nan"), -float("inf"), float("inf")], dtype=dtype, device="npu")
    for x in (torch.ones_like(values), values):
        _assert_exact_values(compiled(x), torch.relu(x))
    partition, = reports[0].partitions
    assert partition.compiled_calls == 2 and not partition.fallback_calls


@tilelang.testing.requires_ascend
@runtime_targets
def test_fused_gemm_relu_keeps_its_scalar_predicate(target):
    model = torch.fx.symbolic_trace(lambda x, w, b: torch.relu(x @ w + b))
    x = torch.eye(32, dtype=torch.bfloat16, device="npu")
    bias = torch.tensor([1, -1, 0, -0.0, float("nan"), float("inf"), -float("inf"), 0] * 4, dtype=x.dtype, device="npu")
    inputs = (x, -x, bias)
    mod = make_fusion_candidate(fx_to_relax(model, inputs))
    runner = build_runner(mod, GraphConfig(target=target))
    kernel, = runner.kernels.values()
    assert kernel.prim_func.attrs["tl.graph_schedule"] == "gemm_epilogue"
    _assert_exact_values(runner(*inputs), model(*inputs))


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("shape,axis", [((3, 1), -1), ((3, 128), -1), ((3, 16384), -1), ((2, 9, 3), 1)])
def test_sum_zero_sign_after_warmup(target, shape, axis):
    def model(x):
        total = x.sum(axis)
        return total, 1.0 / total, x.mean(axis, keepdim=True)

    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target=target))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    x = torch.full(shape, -0.0, dtype=torch.float32)
    # Leave one all-negative-zero slice, mix both zero signs in another,
    # and distinguish cancellation from negative zero in the last slice.
    first = x.select(axis, 0)
    first[..., 0] = 0.0
    if shape[axis] > 1:
        first[..., 1], x.select(axis, -1)[..., 1] = 1.0, -1.0
    x = x.npu()
    for value in (torch.ones_like(x), x):
        for actual, expected in zip(compiled(value), model(value), strict=True):
            _assert_exact_values(actual.cpu(), expected.cpu())
    report, = reports
    assert not report.native_nodes and report.partitions
    assert all(part.compiled_calls == 2 and not part.fallback_calls for part in report.partitions)
