"""Exercise the graph-generated reductions used by the fused Ascend schedules."""

import pytest
import tilelang.testing
import torch
from dataclasses import replace
from torch_tilelang import UnsupportedGraphError
from torch_tilelang.device import Schedule, emit
from tests.ascend._programs import lower, source, executable
from tests.ascend._targets import TARGETS, assert_kernel_backends, compile_kernel, runtime_targets


def row_scale(squares):
    return torch.rsqrt(squares.mean(-1, keepdim=True) + 1e-20)


def normalize(squares, x, weight):
    return (weight.float() * (x * row_scale(squares))).to(torch.bfloat16)


def scaled_row(squares, first, second):
    scale = torch.rsqrt(squares.mean(-1) + 1e-20)
    return (second * (scale * first)) * 0.125


def product_sum(w1, w2, x, y):
    return ((x * (w1.float() * w2.float())) * y).sum(-1)


def weighted_sum(numerator, denominator, values):
    return (values * (numerator / denominator)).sum(dim=1, keepdim=True)


_FP, _BF = torch.float32, torch.bfloat16
_ROW = ((2, 7, 64), _FP)
_HEAD = ((2, 7, 4, 64), _FP)
_STAT = ((2, 7, 4), _FP)
_HEAD_WEIGHT = ((4, 64), _BF)
_MIDDLE = ((2, 2, 64), _FP)
_CASES = pytest.mark.parametrize(
    "model,spec,rule",
    [
        pytest.param(
            lambda x, w: (w * x.float()).sum(1), [((2, 3, 193), _BF), ((2, 3, 1), _FP)], "column_reduce", id="broadcast-weight-first"
        ),
        pytest.param(lambda x, w: (x.float() * w).sum(1), [((3, 4, 259), _BF), ((3, 4, 1), _FP)], "column_reduce", id="broadcast-weight"),
        pytest.param(
            lambda x, w: (x * w).sum(1, keepdim=True), [((2, 5, 64), _FP), ((2, 5, 1), _FP)], "column_reduce", id="broadcast-weight-keepdim"
        ),
        pytest.param(row_scale, [((2, 7, 256), _FP)], "row_reduce", id="row-scale"),
        pytest.param(normalize, [_ROW, _ROW, ((64,), _BF)], "row_reduce", id="bfloat16-weight"),
        pytest.param(normalize, [((9, 32), _FP), ((9, 32), _FP), ((32,), _FP)], "row_reduce", id="float-weight"),
        pytest.param(normalize, [((1, 65), _FP), ((1, 65), _FP), ((65,), _BF)], "row_reduce", id="single-row-odd-width"),
        pytest.param(scaled_row, [_HEAD, _STAT, _STAT], "row_reduce", id="scaled-row"),
        pytest.param(product_sum, [_HEAD_WEIGHT, _HEAD_WEIGHT, _HEAD, _HEAD], "row_reduce", id="product-sum"),
        pytest.param(weighted_sum, [_MIDDLE, ((2, 1, 64), _FP), _MIDDLE], "column_reduce", id="weighted-sum"),
        pytest.param(
            lambda x, w: torch.relu((x * w).sum(1)), [((2, 1025, 5), _FP), ((2, 1025, 1), _FP)], "column_reduce", id="long-weighted-sum"
        ),
        pytest.param(
            lambda x, w: torch.relu((x * w).sum(1)), [((16, 2049, 64), _FP), ((16, 2049, 1), _FP)], "column_reduce", id="tiled-weighted-sum"
        ),
        pytest.param(lambda x: x * x.mean(-1, keepdim=True), [((2, 16385), _FP)], "row_reduce", id="long-row-broadcast"),
        pytest.param(lambda x: x * x.mean(-1, keepdim=True), [((2, 17408), _FP)], "row_reduce", id="packed-row-broadcast"),
        pytest.param(
            weighted_sum,
            [((1, 3, 5), _FP), ((1, 1, 5), _FP), ((1, 3, 5), _FP)],
            "column_reduce",
            id="weighted-sum-odd-axis",
        ),
    ],
)


def _candidate(model, spec):
    inputs = tuple(torch.empty(shape, dtype=dtype, device="meta") for shape, dtype in spec)
    program = lower(model, inputs)
    (func,) = program.functions
    return program, func


@_CASES
@pytest.mark.parametrize("target", TARGETS)
def test_fused_reduction_codegen(model, spec, rule, target):
    program, func = _candidate(model, spec)
    assert func.attrs["tl.graph_schedule"] == rule
    assert len(func.params) == len(spec) + 1
    assert set(program.groups[0].inputs) == set(program.graph.inputs)
    code = source(func, target)
    assert code.count("with pto.simt(" if target == "pto" else "asc_vf_call<") == 1


@pytest.mark.parametrize(
    "fn",
    [
        lambda x, y: (x * y.permute(1, 0, 2)).sum(1),
        lambda x, y: (x[:, 1:] * y[:, :-1]).sum(-1),
        lambda x, y: torch.where(x > 0, x * y, x).sum(-1),
    ],
)
def test_fused_reduction_does_not_assume_identity_indexing(fn):
    x = torch.empty((4, 4, 64), device="meta")
    with pytest.raises(UnsupportedGraphError):
        lower(fn, (x, x))


def test_mean_does_not_broadcast_back_over_an_unrelated_axis():
    x = torch.empty((5, 5), device="meta")
    # Without keepdim this expression normalizes columns, not original rows.
    program = lower(lambda x: x * torch.rsqrt(x.mean(-1)), (x,))
    assert len(program.groups) == 2


@tilelang.testing.requires_ascend
@_CASES
@runtime_targets
def test_fused_reduction_executes_on_ascend(model, spec, rule, target):
    mod, _ = _candidate(model, spec)
    runner = executable(mod, target)
    (kernel,) = runner.kernels.values()
    assert kernel.prim_func.attrs["tl.graph_schedule"] == rule
    assert_kernel_backends((kernel,), target)

    generator = torch.Generator().manual_seed(41)
    inputs = [torch.randn(shape, generator=generator).to(dtype) for shape, dtype in spec]
    if model in (row_scale, scaled_row, normalize):
        # The squared-values buffer is a real input. It can differ from x*x.
        inputs[0].abs_()
        rows = inputs[0].reshape(-1, inputs[0].size(-1))
        if len(rows) >= 4:
            rows[0].zero_()
            rows[1].fill_(2.0**-24)
            rows[2, -1] = float("nan")
            rows[3, -1] = float("inf")
    if model is weighted_sum:
        inputs[1].abs_().add_(0.25)
        inputs[1][0, 0, 0] = 0
        inputs[0][0, :, 0] = 0  # 0/0 must propagate across the reduction.
    inputs = [x.to("npu") for x in inputs]

    def compare():
        actual = runner(*inputs).cpu()
        expected = model(*inputs).cpu()
        rtol = 1.6e-2 if expected.dtype == torch.bfloat16 else 1.0e-4
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=1e-5, equal_nan=True)

    compare()
    if model is normalize:
        # The warmed executable must read the current affine weights each call.
        inputs[2].neg_().add_(0.5)
        compare()


@tilelang.testing.requires_ascend
@runtime_targets
def test_broadcast_weighted_sum_rounds_products_before_cancellation(target):
    def weighted(x, w):
        return (x * w).sum(1)

    mod, _ = _candidate(weighted, [_MIDDLE, ((2, 2, 1), _FP)])
    runner = executable(mod, target)
    x = torch.zeros(2, 2, 64, device="npu")
    w = torch.full((2, 2, 1), 127.984375, device="npu")
    torch.testing.assert_close(runner(x, w), weighted(x, w))
    # The first pair cancels after rounding. The second overflows to +inf and -inf.
    x[0, 0], x[0, 1] = 128.015625, -128.015625
    x[1, 0], x[1, 1] = 1e38, -1e38
    torch.testing.assert_close(runner(x, w), weighted(x, w), rtol=0, atol=0, equal_nan=True)


@tilelang.testing.requires_ascend
@runtime_targets
def test_weighted_sum_preserves_reordered_input_abi(target):
    spec = [_MIDDLE, ((2, 1, 64), _FP), _MIDDLE]
    mod, _ = _candidate(weighted_sum, spec)
    (group,) = mod.groups
    order = [2, 0, 1]
    reordered = replace(group, inputs=tuple(mod.graph.inputs[i] for i in order))
    kernel = compile_kernel(emit(reordered, Schedule()), target)
    generator = torch.Generator().manual_seed(108)
    inputs = [torch.randn(shape, generator=generator).to("npu") for shape, _ in spec]
    inputs[1].abs_().add_(0.25)
    actual = kernel(*(inputs[i] for i in order))
    torch.testing.assert_close(actual.cpu(), weighted_sum(*inputs).cpu(), rtol=1e-4, atol=1e-5)
