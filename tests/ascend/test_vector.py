"""Numerical and storage checks through the public FX backend."""

import pytest
import tilelang.testing
import torch
import torch.nn.functional as F

from tests.ascend._targets import TARGETS
from torch_tilelang import GraphConfig, make_backend


@pytest.fixture(params=TARGETS)
def backend(request):
    return make_backend(GraphConfig(target=request.param))


def check(backend, fn, *batches):
    graph = torch.fx.symbolic_trace(fn)
    run = backend(graph, batches[0])
    with torch.inference_mode():
        for batch in batches:
            reference = fn(*batch)
            result = run(*batch)
            torch.testing.assert_close(result, reference, equal_nan=True, check_stride=True)
            if isinstance(result, torch.Tensor):
                result, reference = (result,), (reference,)
            for actual, expected in zip(result, reference, strict=True):
                zeros = (actual == 0) & (expected == 0)
                assert not ((actual.signbit() != expected.signbit()) & zeros).any()
    report = run.graph_report
    assert not report.native_nodes
    assert report.partitions
    for part in report.partitions:
        assert part.compiled_calls == len(batches)
        assert part.fallback_calls == 0
        assert part.kernel_count > 0


@tilelang.testing.requires_ascend
def test_nonfinite_arithmetic_on_reuse(backend):
    def arithmetic(x):
        return x * -0.0, x / 0.0, x - x, torch.relu(x)

    ordinary = torch.arange(32, device="npu", dtype=torch.float32)
    special = torch.tensor([-1.0, -0.0, 0.0, 2.0, float("inf"), -float("inf"), float("nan"), 3.0]).repeat(4).npu()
    check(backend, arithmetic, (ordinary,), (special,))


@tilelang.testing.requires_ascend
def test_broadcast_preserves_intermediate_rounding(backend):
    def residual(x, y):
        return ((x + y) - x).float()

    x = torch.full((7, 1, 64), 1024.0, dtype=torch.float16, device="npu")
    y = torch.full((1, 3, 1), 0.25, dtype=torch.float16, device="npu")
    check(backend, residual, (x, y), (x * 0.125, y))


@tilelang.testing.requires_ascend
def test_transposed_and_sliced_inputs(backend):
    def add(x, y):
        return x + y

    x = torch.arange(35 * 12, dtype=torch.float32, device="npu").view(12, 35).t()
    y = torch.arange(12, dtype=torch.bfloat16, device="npu")
    check(backend, add, (x, y), ((-x.t()).t(), y))

    def gelu(x):
        return F.gelu(x)

    data = torch.linspace(-7.0, 7.0, 35 * 12 + 1).bfloat16().npu()
    check(backend, gelu, (data[1:].view(35, 12),), (data[:-1].view(35, 12),))


@tilelang.testing.requires_ascend
def test_middle_and_last_axis_extrema(backend):
    def maxima(x):
        return x.amax(1), x.amax(-1, keepdim=True)

    data = torch.arange(7 * 9 * 37, dtype=torch.float32).reshape(7, 9, 37)
    special = data.clone()
    special[0, :, 3] = -float("inf")
    special[1, 3, 11] = float("nan")
    special[2] = -0.0
    check(backend, maxima, (data.npu(),), (special.npu(),))


@tilelang.testing.requires_ascend
def test_weighted_sum_and_scaled_softmax(backend):
    def weighted(x, weights):
        return (x.float() * weights).sum(-2), (x * 0.125).softmax(-1)

    x = torch.linspace(-3, 3, 13 * 5 * 128).view(13, 5, 128).bfloat16().npu()
    weights = torch.linspace(0.1, 0.9, 13 * 5).view(13, 5, 1).npu()
    check(backend, weighted, (x, weights), (-x, weights + 0.25))


@tilelang.testing.requires_ascend
def test_rms_norm_tail_and_mixed_precision(backend):
    def norm(x, w):
        return F.rms_norm(x, (67,), w, eps=1e-6)

    x = torch.linspace(-1, 1, 35 * 67).reshape(35, 67).bfloat16().npu()
    w = torch.linspace(0.2, 1.2, 67).npu()
    check(backend, norm, (x, w), (x * -0.5, w))
