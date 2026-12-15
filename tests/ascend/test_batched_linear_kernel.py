"""Check one live-weight projection over compact leading dimensions."""

import pytest
import torch

import tilelang.testing
from torch_tilelang import GraphConfig
from tests.ascend.test_backend import _BACKENDS, _capture_backend, _config, matmul_settings  # noqa: F401


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode])
@pytest.mark.parametrize("dtype, shape, n", [
    (torch.bfloat16, (1, 5, 64), 32),
    (torch.float16, (2, 3, 5, 17), 19),
    (torch.float32, (2, 7, 33), 1),
])
def test_batched_linear_reuses_weights(target, execution_backend, mode, dtype, shape, n):
    torch._dynamo.reset()
    backend, reports = _capture_backend(_config(target, execution_backend, partition_policy="ordered"))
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
def test_batched_linear_rechecks_precision(matmul_settings):  # noqa: F811
    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(partition_policy="ordered"))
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
