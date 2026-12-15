"""Device-level checks for alternating matrix normalization."""

import pytest
import torch

import tilelang
import tilelang.testing
from torch_tilelang import GraphConfig
from torch_tilelang.compat.tilelang import lower_for_source
from torch_tilelang.schedules.ascend.normalization import build_normalization
from tests.ascend.test_backend import _capture_backend, _config


@pytest.mark.parametrize("target", ["ascend", pytest.param("pto", marks=pytest.mark.pto)])
def test_normalization_single_vector_function(target):
    config = GraphConfig(target=target)
    kernel = build_normalization((2, 5, 4, 4), -2, 39, 1e-6, config)
    source = lower_for_source(kernel, config).kernel_source
    assert source.count("with pto.simt(" if target == "pto" else "asc_vf_call<") == 1


def _reference(x, first_axis, steps, epsilon):
    for step in range(steps):
        axis = first_axis if step % 2 == 0 else -3 - first_axis
        x = x / (x.sum(axis, keepdim=True) + epsilon)
    return x


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target", ["ascend", pytest.param("pto", marks=pytest.mark.pto)])
@pytest.mark.parametrize("shape,axis,steps,epsilon", [
    ((2, 5, 4, 4), -2, 39, 1e-6),
    ((3, 2), -1, 2, 0.25),
    ((3, 17, 4, 8), -1, 6, 0.125),
    ((7, 5, 3), -2, 3, 0.01),
])
def test_normalization_execution(target, shape, axis, steps, epsilon):
    config = GraphConfig(target=target, threads=8, num_cores=3)
    kernel = build_normalization(shape, axis, steps, epsilon, config)
    compiled = tilelang.compile(kernel, target=target, out_idx=-1)
    x = torch.rand(shape, generator=torch.Generator().manual_seed(13)).npu()
    torch.testing.assert_close(compiled(x), _reference(x, axis, steps, epsilon), atol=1e-6, rtol=1e-5)

    # The same specialization also has to preserve nonfinite propagation.
    x.flatten()[0] = torch.nan
    x.flatten()[-1] = torch.inf
    torch.testing.assert_close(compiled(x), _reference(x, axis, steps, epsilon), equal_nan=True, atol=1e-6, rtol=1e-5)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("axis", [-1, -2])
def test_cancellation_preserves_short_axis_order(axis):
    shape = (2, 4, 4)
    kernel = build_normalization(shape, axis, 2, 0.5)
    compiled = tilelang.compile(kernel, target="ascend", out_idx=-1)
    x = torch.ones(shape, dtype=torch.float32)
    # The first denominator is 2.5. Sequential addition would round away
    # both small terms and change all the second-stage column/row sums.
    if axis == -1:
        x[0, 0] = torch.tensor([1.0, 1.0, -1e10, 1e10])
    else:
        x[0, :, 0] = torch.tensor([1.0, 1e10, 1.0, -1e10])
    x = x.npu()
    torch.testing.assert_close(compiled(x), _reference(x, axis, 2, 0.5), atol=1e-6, rtol=1e-5)


@tilelang.testing.requires_ascend
def test_repeated_normalization_after_softmax(kernel_count_timer):
    def fn(x):
        return _reference(x.softmax(-1) + 1e-6, -2, 39, 1e-6)

    torch._dynamo.reset()
    backend, reports = _capture_backend(_config("ascend", "tvm_ffi", partition_policy="ordered", fusion="profile"))
    compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
    for seed in (4, 13):
        x = torch.randn((1, 5, 4, 4), generator=torch.Generator().manual_seed(seed)).npu()
        torch.testing.assert_close(compiled(x), fn(x), atol=1e-6, rtol=1e-5)

    report, = reports
    assert not report.native_nodes
    part, = report.partitions
    assert part.compiled_calls == 2 and not part.fallback_calls
    assert part.fusion_decision.accepted, part.fusion_decision.reason
    assert "alternating_normalization(39)" in part.fusion_decision.reason
    assert kernel_count_timer[-1][-1] == part.kernel_count
    assert sum(k.name.startswith("alternating_normalization") for k in part.kernels) == 1
