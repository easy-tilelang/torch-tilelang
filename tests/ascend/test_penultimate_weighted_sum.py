"""Coverage for broadcasting one FP32 weight per penultimate-axis row."""

import pytest
import torch

import tilelang.testing
from tests.ascend.test_operators import _BACKENDS
from torch_tilelang import GraphConfig, fx_to_relax
from torch_tilelang.fusion import kernel_count, make_fusion_candidate
from torch_tilelang.runtime import build_runner
from torch_tilelang.schedules.ascend.reduction_prologue import try_schedule_reduction_prologue
from torch_tilelang.schedules.ascend.schedule import schedule_primfunc
from tvm import te, tirx


def _cast_output(x, w):
    return (w * x.float()).sum(dim=2).to(x.dtype)


def _keep_output(x, w):
    return (x.float() * w).sum(dim=-2, keepdim=True)


_CASES = pytest.mark.parametrize("model,shape,dtype,launches", [
    (_cast_output, (2, 3, 4, 64), torch.bfloat16, 2),
    (_keep_output, (3, 2, 7, 65), torch.float16, 1),
    (_keep_output, (2, 1, 3, 5, 73), torch.float32, 1),
])


def _candidate(model, shape, dtype):
    inputs = torch.empty(shape, dtype=dtype, device="meta"), torch.empty((*shape[:-1], 1), device="meta")
    mod = fx_to_relax(torch.fx.symbolic_trace(model), inputs)
    return make_fusion_candidate(mod)


@_CASES
def test_penultimate_weighted_sum_fuses(model, shape, dtype, launches):
    mod = _candidate(model, shape, dtype)
    assert kernel_count(mod) == launches
    reductions = [f for f in mod.functions.values() if isinstance(f, tirx.PrimFunc) and len(f.params) == 3]
    reduction, = reductions
    scheduled = schedule_primfunc(reduction)
    assert scheduled.attrs["tl.graph_schedule"] == "fused_middle_axis_weighted_sum"


def test_penultimate_weighted_sum_rejects_permuted_batch_axes():
    x = te.placeholder((3, 3, 4, 64), dtype="float32")
    w = te.placeholder((3, 3, 4, 1), dtype="float32")
    k = te.reduce_axis((0, 4), "k")
    out = te.compute((3, 3, 64), lambda a, b, j: te.sum(x[a, b, k, j] * w[b, a, k, 0], axis=k))
    assert try_schedule_reduction_prologue(te.create_prim_func([x, w, out])) is None


@tilelang.testing.requires_ascend
@_CASES
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
def test_penultimate_weighted_sum_executes(model, shape, dtype, launches, target, execution_backend):
    config = GraphConfig(target=target, execution_backend=execution_backend)
    runner = build_runner(_candidate(model, shape, dtype), config)
    assert runner.kernel_count == launches
    generator = torch.Generator().manual_seed(17)
    x = torch.randn(shape, generator=generator).to(device="npu", dtype=dtype)
    for _ in range(2):
        w = torch.randn((*shape[:-1], 1), generator=generator).npu()
        torch.testing.assert_close(runner(x, w), model(x, w), rtol=1e-4, atol=1e-5, check_stride=True)
