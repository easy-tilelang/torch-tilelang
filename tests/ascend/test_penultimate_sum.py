"""Static penultimate sums with multiple leading batch dimensions."""

import pytest
import torch

import tilelang.testing
from tests.ascend.test_backend import _assert_graph_kernels, _BACKENDS, _capture_backend, _capture_kernels, _config
from tests.ascend.test_operators import reduction_program
from torch_tilelang.schedules.ascend.operators import try_schedule_reduction


@pytest.mark.parametrize("op", ["max", "mean"])
def test_higher_rank_penultimate_schedule_only_accepts_sum(op):
    func = reduction_program(op, shape=(3, 2, 7, 4), dim=-2)
    assert try_schedule_reduction(func) is None


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("extent,columns", [(4, 1), (5, 1), (4, 4)], ids=["contiguous", "odd-tail", "strided"])
def test_short_penultimate_sum_order_after_warmup(monkeypatch, target, execution_backend, extent, columns):
    def model(x):
        return x.sum(-2)

    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend, partition_policy="ordered"))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    # The wrong pairing loses both small terms in batch 0 and overflows in batch 1.
    rows = torch.tensor([[1.0, 1.0, -1e10, 1e10, 7.0], [3e38, -3e38, 3e38, -3e38, 7.0]], dtype=torch.float32)[:, :extent]
    if columns > 1:
        rows = rows[:, [0, 2, 1, 3]]
    x = rows[:, None, :, None].repeat(1, 3, 1, columns).npu()
    warmup = torch.ones_like(x)
    torch.testing.assert_close(compiled(warmup), model(warmup), rtol=0, atol=0)
    torch.testing.assert_close(compiled(x), model(x), rtol=0, atol=0)
    _assert_graph_kernels(reports, kernels, execution_backend, {"middle_axis_sum"})


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("shape,dim,keepdim,dtype", [
    ((2, 3, 5, 7), -2, True, torch.float32),
    ((1, 2, 3, 8, 35), 3, False, torch.bfloat16),
    ((2, 3, 16385, 2), 2, False, torch.float16),
    ((2, 3, 1, 7), 2, True, torch.float32),
    ((1, 2, 3, 1, 7), -2, False, torch.float32),
])
def test_penultimate_sum_execution(monkeypatch, target, execution_backend, shape, dim, keepdim, dtype):
    def model(x):
        return x.sum(dim=dim, keepdim=keepdim)

    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend, partition_policy="ordered"))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    # Sparse inputs make every output exactly representable, even across chunks.
    x = torch.zeros(shape, dtype=dtype)
    row = x[..., -1, :]
    row.copy_(torch.arange(row.numel()).reshape_as(row) % 19)
    if shape[-2] == 1:
        row[..., 0] = -0.0
        row[..., 1] = torch.tensor(1, dtype=torch.int32).view(torch.float32)
    for value in (x.npu(), (-x).npu()):
        result = compiled(value)
        assert result.data_ptr() != value.data_ptr()
        expected = model(value)
        torch.testing.assert_close(result, expected, rtol=0, atol=0, check_stride=True)
        assert torch.equal(result.cpu().signbit(), expected.cpu().signbit())
    _assert_graph_kernels(reports, kernels, execution_backend, {"middle_axis_sum"})
