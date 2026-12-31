"""Static penultimate sums with multiple leading batch dimensions."""

import pytest
import torch

import tilelang.testing
from tests.ascend._targets import runtime_targets
from torch_tilelang import GraphConfig, UnsupportedGraphError, make_backend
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


def _check_sum_and_mean(target, x, dim, *, rtol, atol):
    def model(x):
        return x.sum(dim), x.mean(dim, keepdim=True)

    for values in ((torch.ones_like(x), x), (x,)):
        run = make_backend(GraphConfig(target=target))(torch.fx.symbolic_trace(model), (values[0],))
        for value in values:
            torch.testing.assert_close(run(value), model(value), rtol=rtol, atol=atol, check_stride=True)
        (part,) = run.graph_report.partitions
        assert not run.graph_report.native_nodes
        assert part.compiled_calls == len(values) and not part.fallback_calls


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize(
    "shape,dim,random",
    [
        pytest.param((2, 65536, 4), 1, False, id="repeated-fraction"),
        pytest.param((4, 8192, 256), 1, True, id="cancellation"),
        pytest.param((2, 2097152, 1), 1, False, id="single-column"),
        pytest.param((2, 2097152), -1, False, id="last-axis"),
    ],
)
def test_long_accumulation_on_first_call_and_reuse(target, shape, dim, random):
    inputs = torch.randn(shape, generator=torch.Generator().manual_seed(42)) if random else torch.full(shape, 0.1)
    _check_sum_and_mean(target, inputs.npu(), dim, rtol=1e-4, atol=1e-5)


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize(
    "shape,indices",
    [
        ((2, 32, 4), (0, 1, 16)),
        ((2, 32, 32), (0, 1, 16)),
        ((2, 32, 64), (0, 1, 16)),
        ((2, 32, 1024), (0, 1, 16)),
        ((4, 32, 128), (0, 1, 16)),
        ((4, 2048, 64), (0, 1, 16)),
        ((4, 2048, 64), (0, 1, 256)),
        ((4, 2048, 64), (0, 62, 63)),
        ((256, 2048, 112), (0, 16, 17)),
        ((128, 2048, 96), (0, 62, 63)),
        ((4, 8192, 256), (0, 16, 4096)),
        ((4, 8192, 256), (0, 128, 256)),
        ((2, 65536, 4), (0, 1, 256)),
        ((2, 65536, 4), (0, 1, 512)),
    ],
)
def test_column_cancellation_on_first_call_and_reuse(target, shape, indices):
    # Swap the cancelling term between the near and distant rows. Either
    # pairing can lose a unit (first pair of columns) or overflow (second).
    rows = torch.tensor(
        [
            [1e8, 1e8, 3e38, 3e38],
            [-1e8, 1, -3e38, 3e38],
            [1, -1e8, 3e38, -3e38],
        ],
        dtype=torch.float32,
    )
    x = torch.zeros(shape, dtype=torch.float32)
    x[:, indices] = rows.repeat(1, shape[-1] // 4)
    x[1::2].neg_()
    _check_sum_and_mean(target, x.npu(), 1, rtol=0, atol=0)


@pytest.mark.parametrize(
    "shape,width",
    [((256, 2048, 112), 2), ((4, 2048, 64), 1), ((64, 2048, 63), 1), ((17, 2048, 62), 1), ((64, 4097, 112), 1)],
)
def test_column_pair_loads_require_complete_output_tiles(shape, width):
    kernel = single(lambda x: x.sum(1), (torch.empty(shape, device="meta"),))
    assert int(kernel.attrs["tl.graph_vector_width"]) == width


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_column_tile_crosses_batches_with_incomplete_row_group(target, dtype):
    # A 16-column tile spans two batches. Give the first and last rows
    # independent batch and column markers so a misplaced pair is visible.
    x = torch.zeros((32, 2049, 62), dtype=dtype)
    x[:, 0] = torch.arange(32)[:, None]
    x[:, -1] = torch.arange(62)
    _check_sum_and_mean(target, x.npu(), 1, rtol=1e-6, atol=0)


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_column_cancellation(target, dtype):
    # All copies of the residual are representable in the output dtype.
    # An FP32 accumulator alone cannot retain it next to the largest term.
    x = torch.zeros((4, 2048, 64), dtype=dtype)
    if dtype == torch.float16:
        x[:, 0], x[:, 1], x[:, 256] = 65504, -65504, 0.001
    else:
        x[::2, 0], x[::2, 1], x[::2, 256] = 1e8, -1e8, 1
        x[1::2, 0], x[1::2, 1], x[1::2, 256] = 3e38, -3e38, 3e38
    x[..., 1::2].neg_()
    _check_sum_and_mean(target, x.npu(), 1, rtol=0, atol=0)


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("extent", [1025, 2048])
def test_wide_column_sum_tail_and_signed_zero(target, extent):
    def model(x):
        return x.sum(1)

    x = torch.full((8, extent, 1024), -0.0, dtype=torch.float32)
    x[:, -1, ::2] = 1
    x = x.npu()
    warmup = torch.ones_like(x)
    run = make_backend(GraphConfig(target=target))(torch.fx.symbolic_trace(model), (warmup,))
    for value in (warmup, x):
        actual, expected = run(value), model(value)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.equal(actual.signbit(), expected.signbit())
    assert run.graph_report.partitions[0].compiled_calls == 2


@tilelang.testing.requires_ascend
@runtime_targets
def test_mixed_column_pairing_after_warmup(target):
    def model(x):
        return x.sum(1)

    # On some devices the last batch uses a different tree for identical rows.
    x = torch.zeros((3, 32, 32), dtype=torch.float32)
    x[:, 0], x[:, 1], x[:, 16] = 1e8, -1e8, 1
    x = x.npu()
    warmup = torch.ones_like(x)
    run = make_backend(GraphConfig(target=target))(torch.fx.symbolic_trace(model), (warmup,))
    expected = model(x)
    torch.testing.assert_close(run(warmup), model(warmup), rtol=0, atol=0)
    torch.testing.assert_close(run(x), expected, rtol=0, atol=0)
    (part,) = run.graph_report.partitions
    if expected.min().item() != expected.max().item():
        assert part.fallback_calls == 2 and not part.compiled_calls
    else:
        assert part.compiled_calls == 2 and not part.fallback_calls


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("extent", [9, 16, 31])
def test_column_tree_cancels_large_pairs_before_adding_smaller_terms(target, extent):
    def model(x):
        return x.sum(1)

    split = 1 << ((extent - 1).bit_length() - 1)
    x = torch.zeros((2, extent, 64))
    x[0, 0], x[0, 1], x[0, split] = 1e10, 1, -1e10
    x[1, 0], x[1, 1], x[1, split] = 3e38, 3e38, -3e38
    x = x.npu()
    warmup = torch.ones_like(x)
    run = make_backend(GraphConfig(target=target))(torch.fx.symbolic_trace(model), (warmup,))
    for value in (warmup, x):
        torch.testing.assert_close(run(value), model(value), rtol=0, atol=0)
    assert run.graph_report.partitions[0].compiled_calls == 2


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("shape", [(2, 65537, 4), (8, 4096, 256), (8, 4097, 256)])
def test_long_column_softmax_retains_small_terms(target, shape):
    def model(x):
        return x.softmax(1)

    # All but the peak are smaller than half an FP32 ulp at 1.0.
    x = torch.full(shape, -17.0, device="npu")
    x[:, 0] = 0
    run = make_backend(GraphConfig(target=target))(torch.fx.symbolic_trace(model), (x,))
    torch.testing.assert_close(run(x), model(x), rtol=1e-4, atol=1e-7)
    assert run.graph_report.partitions[0].compiled
