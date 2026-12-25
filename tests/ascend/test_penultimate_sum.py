"""Static penultimate sums with multiple leading batch dimensions."""

import pytest
import torch

import tilelang.testing
from tests.ascend._targets import runtime_targets
from torch_tilelang import GraphConfig, UnsupportedGraphError
from tests.ascend._helpers import _assert_graph_kernels, _capture_backend, _capture_kernels
from tests.ascend._programs import single


@pytest.mark.parametrize("op", ["max", "mean"])
def test_higher_rank_penultimate_schedule_only_accepts_sum(op):
    x = torch.empty((3, 2, 7, 4), device="meta")
    reduce = torch.amax if op == "max" else torch.mean
    with pytest.raises(UnsupportedGraphError):
        single(lambda x: reduce(x, dim=-2), (x,))


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("extent,columns", [(4, 1), (5, 1), (4, 4)], ids=["contiguous", "odd-tail", "strided"])
def test_short_penultimate_sum_order_after_warmup(monkeypatch, target, extent, columns):
    def model(x):
        return x.sum(-2)

    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(GraphConfig(target=target))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    # The wrong pairing loses both small terms in batch 0 and overflows in batch 1.
    rows = torch.tensor([[1.0, 1.0, -1e10, 1e10, 7.0], [3e38, -3e38, 3e38, -3e38, 7.0]], dtype=torch.float32)[:, :extent]
    if columns > 1:
        rows = rows[:, [0, 2, 1, 3]]
    x = rows[:, None, :, None].repeat(1, 3, 1, columns).npu()
    warmup = torch.ones_like(x)
    torch.testing.assert_close(compiled(warmup), model(warmup), rtol=0, atol=0)
    torch.testing.assert_close(compiled(x), model(x), rtol=0, atol=0)
    _assert_graph_kernels(reports, kernels, target, {"column_reduce"})


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize(
    "shape,dim,keepdim,dtype",
    [
        ((2, 3, 5, 7), -2, True, torch.float32),
        ((1, 2, 3, 8, 35), 3, False, torch.bfloat16),
        ((2, 3, 16385, 2), 2, False, torch.float16),
        ((2, 3, 1, 7), 2, True, torch.float32),
        ((1, 2, 3, 1, 7), -2, False, torch.float32),
    ],
)
def test_penultimate_sum_execution(monkeypatch, target, shape, dim, keepdim, dtype):
    def model(x):
        return x.sum(dim=dim, keepdim=keepdim)

    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(GraphConfig(target=target))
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
    _assert_graph_kernels(reports, kernels, target, {"column_reduce"})
