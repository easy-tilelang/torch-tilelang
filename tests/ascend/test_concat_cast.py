"""Check segmented copies and optional widening for ordered concatenation."""

import pytest
import torch

import tilelang.testing
from torch_tilelang import GraphConfig, build_runner, fx_to_relax, semantics
from torch_tilelang.device import Schedule, emit
from torch_tilelang.planning import Policy, plan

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
    graph = semantics.trace(traced, inputs)
    _, baseline = plan(graph)
    assert [group.root.op for group in baseline] == ["cat", "cast"]
    _, (candidate,) = plan(graph, Policy(inline=True))
    assert [v.op for v in candidate.nodes] == ["cat", "cast"]
    attrs = emit(candidate, Schedule()).attrs
    assert attrs["tl.graph_schedule"] == "concat_cast"
    assert int(attrs["tl.graph_vector_width"]) == (1 if shapes[0][-1] % 4 else 4)


@pytest.mark.parametrize(
    "convert",
    [
        lambda z: z.half(),
        lambda z: z.float().relu(),
        lambda z: z.relu().float(),
    ],
)
def test_concat_cast_rejects_unmatched_computations(convert):
    gm = torch.fx.symbolic_trace(lambda x, y: convert(torch.cat((y, x), dim=1)))
    inputs = [torch.empty((2, 3), dtype=torch.bfloat16) for _ in range(2)]
    graph = semantics.trace(gm, inputs)
    _, groups = plan(graph, Policy(inline=True))
    first, *others = groups
    assert others and len(first.nodes) == 1 and first.root.op == "cat"
    assert first.inputs == graph.inputs[::-1]


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize(
    "dtype,axis,shapes,widths",
    [
        (torch.float32, -1, ((67, 12), (67, 4), (67, 32)), (4, 4, 4)),
        (torch.float32, -1, ((73, 8), (73, 6), (73, 4)), (2, 2, 2)),
        (torch.float16, 1, ((3, 2, 12), (3, 5, 12), (3, 19, 12)), (4, 4, 4)),
        (torch.bfloat16, 0, ((1, 14), (9, 14), (23, 14)), (2, 2, 2)),
        (torch.float32, 0, ((7,), (1,), (1025,)), (1, 1, 1)),
        # An odd destination offset requires scalar stores, including the partial last tile.
        (torch.float32, 0, ((1,), (2044,), (3,)), (1, 1, 1)),
        # The large segment may share its first or last core with the short copies.
        (torch.float16, 0, ((65540,), (2,), (1,)), (4, 2, 1)),
        (torch.bfloat16, -1, ((257, 2), (257, 6), (257, 1024)), (2, 2, 4)),
    ],
)
def test_concat_copies_disjoint_segments(target, dtype, axis, shapes, widths):
    graph = torch.fx.symbolic_trace(lambda x, y, z: torch.cat((x, y, z), dim=axis))
    inputs = [torch.randn(shape, dtype=dtype, device="npu") for shape in shapes]
    runner = build_runner(fx_to_relax(graph, inputs), GraphConfig(target=target))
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
