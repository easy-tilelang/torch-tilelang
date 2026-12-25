"""Run matrix products through the public offline API on both device targets."""

import pytest
import torch
from torch.nn import functional as F

import tilelang.testing
from tests.ascend._targets import assert_kernel_backends, runtime_targets
from torch_tilelang import GraphConfig, build_runner, fx_to_relax


def _compile(fn, args, target):
    mod = fx_to_relax(torch.fx.symbolic_trace(fn), args)
    runner = build_runner(mod, GraphConfig(target=target))
    assert_kernel_backends(runner.kernels.values(), target)
    return runner


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_single_contraction_signed_zero(target, dtype):
    def products(a, b, weight, bias):
        batch = torch.bmm(a.reshape(1, 4, 1), b.reshape(1, 1, 4))
        return torch.mm(a, b), batch, F.linear(a, weight, bias)

    a = torch.tensor([[-0.0], [0.0], [-2.0], [3.0]], device="npu", dtype=dtype)
    b = torch.tensor([[1.0, -1.0, 0.0, -0.0]], device="npu", dtype=dtype)
    args = (a, b, b.t().contiguous(), torch.full((4,), -0.0, device="npu", dtype=dtype))
    runner = _compile(products, args, target)
    assert runner.kernel_count == 3
    for actual, expected in zip(runner(*args), products(*args), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_stride=True)
        assert torch.equal(actual.cpu().signbit(), expected.cpu().signbit())


@tilelang.testing.requires_ascend
@runtime_targets
def test_batched_cube_drains_partial_tiles_before_accumulator_reuse(target):
    # A tail of one row and one column meets another batch on the same core.
    def product(a, b):
        return torch.bmm(a, b)

    a, b = [torch.randint(-2, 3, shape, device="npu").float() for shape in ((4, 257, 782), (4, 782, 385))]
    runner = _compile(product, (a, b), target)
    assert runner.kernel_count == 1
    for rhs in (b, -b):
        torch.testing.assert_close(runner(a, rhs), product(a, rhs), rtol=0, atol=0, check_stride=True)
