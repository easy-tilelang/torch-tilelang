"""Check one live-weight projection over compact leading dimensions."""

import pytest
import torch

import tilelang.testing
from torch_tilelang import GraphConfig
from tests.ascend._targets import runtime_targets
from tests.ascend._helpers import _capture_backend


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode])
@pytest.mark.parametrize(
    "dtype, shape, n",
    [
        (torch.bfloat16, (1, 5, 64), 32),
        (torch.float16, (2, 3, 5, 17), 19),
        (torch.float32, (2, 7, 33), 1),
    ],
)
def test_batched_linear_reuses_weights(target, mode, dtype, shape, n):
    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target=target))
    layer = torch.nn.Linear(shape[-1], n, bias=False, dtype=dtype, device="npu").eval()
    model = torch.compile(layer, backend=backend, fullgraph=True, dynamic=False)
    x = torch.randn(shape, dtype=dtype, device="npu")
    with mode():
        layer.weight.zero_()
        actual, expected = model(x), layer(x)
        torch.testing.assert_close(actual, expected, check_stride=True)
        assert actual._is_view() == expected._is_view()
        actual.detach_()
        # Exercise tail tiles and the rounding of the result before any use.
        layer.weight.fill_(128)
        x[..., 0], x[..., 1] = 1, torch.finfo(dtype).eps / 4
        x[..., 2:] = 0
        x[0, 0].fill_(128)
        torch.testing.assert_close(model(x), layer(x), rtol=0, atol=0, check_stride=True)
        x.uniform_(-3, 3)
        layer.weight.uniform_(-1, 1)
        torch.testing.assert_close(model(x), layer(x), check_stride=True)
    (report,) = reports
    (part,) = report.partitions
    assert part.kernel_count == 1 and part.compiled_calls == 3 and not part.fallback_calls


@tilelang.testing.requires_ascend
def test_batched_linear_rechecks_precision(matmul_settings):
    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig())
    compiled = torch.compile(torch.nn.functional.linear, backend=backend, fullgraph=True, dynamic=False)
    x = torch.ones(2, 3, 32, device="npu")
    w = torch.ones(16, 32, device="npu")
    matmul_settings.allow_hf32 = False
    torch.testing.assert_close(compiled(x, w), torch.nn.functional.linear(x, w))
    matmul_settings.allow_hf32 = True
    torch.testing.assert_close(compiled(x, w), torch.nn.functional.linear(x, w))
    (report,) = reports
    (part,) = report.partitions
    assert part.compiled_calls == part.fallback_calls == 1
    assert "HF32" in part.fallback_reason


@tilelang.testing.requires_ascend
@runtime_targets
def test_batched_bias_and_activation_observe_rounded_product(target, kernel_count_timer):
    def model(a, b, bias):
        return (torch.bmm(a, b) + bias).relu()

    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target=target))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.inference_mode():
        a = torch.ones((3, 7, 5), dtype=torch.float16, device="npu")
        b = torch.zeros((3, 5, 9), dtype=a.dtype, device="npu")
        b[:, 0, :] = 1.0
        b[:, 1, :] = torch.finfo(a.dtype).eps / 4
        bias = torch.tensor([-1.0, -2.0, 0.5], dtype=a.dtype, device="npu").reshape(3, 1, 1)
        for inputs in ((a, b, bias), (-a, b, -bias)):
            torch.testing.assert_close(compiled(*inputs), model(*inputs), rtol=0, atol=0)
    (report,) = reports
    (part,) = report.partitions
    assert part.compiled_calls == 2 and not part.fallback_calls
    assert part.kernel_count == 1 and part.fusion_decision.accepted
