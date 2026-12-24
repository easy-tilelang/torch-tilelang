"""Check segmented copies and optional widening for ordered concatenation."""

import pytest
import torch

import tilelang.testing
from torch_tilelang import GraphConfig, fx_to_relax
from torch_tilelang.config import _ScheduleConfig
from torch_tilelang.fusion import kernel_count, make_fusion_candidate
from torch_tilelang.runtime import build_runner
from torch_tilelang.schedules.ascend import schedule_primfunc
from torch_tilelang.schedules.ascend.concat import try_schedule_concat
from tvm import te, tirx, topi

from tests.ascend._helpers import _capture_backend
from tests.ascend._targets import assert_kernel_backends, runtime_targets


_CASES = pytest.mark.parametrize(
    "dtype, axis, shapes",
    [
        (torch.bfloat16, -1, ((2, 5, 64), (2, 5, 32))),
        (torch.float16, 1, ((3, 1, 16), (3, 8, 16), (3, 12, 16))),
        (torch.bfloat16, 0, ((1, 513), (4, 513))),
    ],
)


@_CASES
def test_concat_cast_candidate(dtype, axis, shapes):
    inputs = tuple(torch.empty(shape, dtype=dtype, device="meta") for shape in shapes)
    if len(inputs) == 2:
        traced = torch.fx.symbolic_trace(lambda x, y: torch.cat((x, y), dim=axis).float())
    else:
        traced = torch.fx.symbolic_trace(lambda x, y, z: torch.cat((x, y, z), dim=axis).float())
    baseline = fx_to_relax(traced, inputs)
    assert kernel_count(baseline) == 2
    candidate = make_fusion_candidate(baseline)
    assert kernel_count(candidate) == 1
    (func,) = (f for f in candidate.functions.values() if isinstance(f, tirx.PrimFunc))
    attrs = schedule_primfunc(func).attrs
    assert attrs["tl.graph_schedule"] == "fused_concat_cast"
    assert int(attrs["tl.graph_vector_width"]) == 1
    assert attrs.get("tl.graph_vector_widths") is None


def test_concat_cast_rejects_unmatched_computations():
    left = te.placeholder((2, 3), "bfloat16", name="left")
    right = te.placeholder((2, 3), "bfloat16", name="right")
    joined = topi.concatenate([left, right], axis=1)
    widened = topi.cast(joined, "float32")
    assert try_schedule_concat(te.create_prim_func([right, left, widened])) is None
    for output in (topi.cast(joined, "float16"), topi.nn.relu(widened), topi.cast(topi.nn.relu(joined), "float32")):
        assert try_schedule_concat(te.create_prim_func([left, right, output])) is None


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("dtype,axis,shapes,widths", [
    (torch.float32, -1, ((67, 12), (67, 4), (67, 32)), (4, 4, 4)),
    (torch.float32, -1, ((73, 8), (73, 6), (73, 4)), (2, 2, 2)),
    (torch.float16, 1, ((3, 2, 12), (3, 5, 12), (3, 19, 12)), (4, 4, 4)),
    (torch.bfloat16, 0, ((1, 14), (9, 14), (23, 14)), (2, 2, 2)),
    (torch.float32, 0, ((7,), (1,), (1025,)), (1, 1, 1)),
    # An odd destination offset requires scalar stores, including the partial last tile.
    (torch.float32, 0, ((1,), (2044,), (3,)), (1, 1, 1)),
    # The large segment spans both cores and shares them with the short copies.
    (torch.float16, 0, ((65540,), (2,), (1,)), (4, 2, 1)),
    (torch.bfloat16, -1, ((257, 2), (257, 6), (257, 1024)), (2, 2, 4)),
])
def test_concat_copies_disjoint_segments(target, dtype, axis, shapes, widths):
    graph = torch.fx.symbolic_trace(lambda x, y, z: torch.cat((x, y, z), dim=axis))
    inputs = [torch.randn(shape, dtype=dtype, device="npu") for shape in shapes]
    runner = build_runner(fx_to_relax(graph, inputs), _ScheduleConfig(target=target, num_cores=2))
    (kernel,) = runner.kernels.values()
    assert runner.kernel_count == 1
    assert_kernel_backends((kernel,), target)
    attrs = kernel.prim_func.attrs
    assert int(attrs["tl.graph_vector_width"]) == min(widths)
    if len(set(widths)) > 1:
        assert tuple(map(int, attrs["tl.graph_vector_widths"])) == widths
    else:
        assert attrs.get("tl.graph_vector_widths") is None
    for step in range(2):
        if step:
            inputs = [-inputs[0], torch.full_like(inputs[1], -0.0), torch.full_like(inputs[2], float("inf"))]
        result, expected = runner(*inputs), graph(*inputs)
        torch.testing.assert_close(result, expected, rtol=0, atol=0, check_stride=True)
        assert torch.equal(result.cpu().signbit(), expected.cpu().signbit())


@tilelang.testing.requires_ascend
@runtime_targets
@_CASES
def test_profile_concat_cast_executes_once(dtype, axis, shapes, target, kernel_count_timer):
    def model(*xs):
        return torch.cat(xs, dim=axis).float()

    torch._dynamo.reset()
    config = GraphConfig(target=target)
    backend, reports = _capture_backend(config)
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.inference_mode():
        inputs = [torch.randn(shape, dtype=dtype, device="npu") for shape in shapes]
        torch.testing.assert_close(compiled(*inputs), model(*inputs), rtol=0, atol=0)
        inputs = [-x for x in inputs]
        inputs[-1].fill_(float("inf"))
        torch.testing.assert_close(compiled(*inputs), model(*inputs), rtol=0, atol=0)
    (report,) = reports
    (part,) = report.partitions
    assert part.compiled_calls == 2 and not part.fallback_calls
    assert part.kernel_count == 1 and part.fusion_decision.accepted
