"""Coverage for broadcasting one FP32 weight per penultimate-axis row."""

import pytest
import torch

import tilelang.testing
from torch_tilelang import UnsupportedGraphError
from tests.ascend._programs import executable, lower
from tests.ascend._targets import runtime_targets


def _cast_output(x, w):
    return (w * x.float()).sum(dim=2).to(x.dtype)


def _keep_output(x, w):
    return (x.float() * w).sum(dim=-2, keepdim=True)


_CASES = pytest.mark.parametrize(
    "model,shape,dtype,launches",
    [
        (_cast_output, (2, 3, 4, 64), torch.bfloat16, 1),
        (_keep_output, (3, 2, 7, 65), torch.float16, 1),
        (_keep_output, (2, 1, 3, 5, 73), torch.float32, 1),
    ],
)


def _candidate(model, shape, dtype):
    inputs = torch.empty(shape, dtype=dtype, device="meta"), torch.empty((*shape[:-1], 1), device="meta")
    return lower(model, inputs)


@_CASES
def test_penultimate_weighted_sum_fuses(model, shape, dtype, launches):
    program = _candidate(model, shape, dtype)
    assert len(program.functions) == launches
    (scheduled,) = program.functions
    assert len(scheduled.params) == 3
    assert scheduled.attrs["tl.graph_schedule"] == "column_reduce"


def test_penultimate_weighted_sum_rejects_permuted_batch_axes():
    x = torch.empty((3, 3, 4, 64), device="meta")
    w = torch.empty((3, 3, 4, 1), device="meta")
    with pytest.raises(UnsupportedGraphError):
        lower(lambda x, w: (x * w.transpose(0, 1)).sum(-2), (x, w))


@tilelang.testing.requires_ascend
@_CASES
@runtime_targets
def test_penultimate_weighted_sum_executes(model, shape, dtype, launches, target):
    runner = executable(_candidate(model, shape, dtype), target)
    assert runner.kernel_count == launches
    generator = torch.Generator().manual_seed(17)
    x = torch.randn(shape, generator=generator).to(device="npu", dtype=dtype)
    for _ in range(2):
        w = torch.randn((*shape[:-1], 1), generator=generator).npu()
        torch.testing.assert_close(runner(x, w), model(x, w), rtol=1e-4, atol=1e-5, check_stride=True)
