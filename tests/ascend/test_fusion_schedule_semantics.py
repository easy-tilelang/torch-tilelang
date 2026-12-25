"""A specialized schedule must account for the entire fused computation."""

import pytest
import torch

import tilelang.testing
from torch_tilelang import semantics
from torch_tilelang.planning import plan, Policy
from torch_tilelang import GraphConfig
from tests.ascend._helpers import _capture_backend


def _activation_case(producer, activation, device):
    if producer == "cat":

        def model(x, y):
            return activation(torch.cat((x, y), dim=1))

        return model, (torch.ones(2, 5, 4, device=device), torch.ones(2, 3, 4, device=device))

    def model(weight, indices, offsets):
        return activation(torch.nn.functional.embedding_bag(indices, weight, offsets, mode="sum"))

    return model, (
        torch.ones(8, 16, device=device),
        torch.tensor([0, 2, 1, 3, 2, 7], device=device),
        torch.tensor([0, 1, 4], device=device),
    )


@pytest.mark.parametrize("producer", ["cat", "embedding_bag"])
@pytest.mark.parametrize("activation", [torch.relu, torch.sigmoid])
def test_unhandled_activation_preserved(producer, activation):
    fn, args = _activation_case(producer, activation, "cpu")
    graph = semantics.trace(torch.fx.symbolic_trace(fn), args)
    _, groups = plan(graph, Policy(inline=True))
    assert len(groups) == 2 and groups[-1].root.op == activation.__name__


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("producer", ["cat", "embedding_bag"])
def test_profile_preserves_relu_after_positive_warmup(producer, kernel_count_timer):
    torch._dynamo.reset()
    model, inputs = _activation_case(producer, torch.relu, "npu")
    backend, reports = _capture_backend(GraphConfig(target="ascend"))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.inference_mode():
        torch.testing.assert_close(compiled(*inputs), model(*inputs))
        # Same signature and storage. Only this second call exposes a lost ReLU.
        inputs[0].neg_()
        torch.testing.assert_close(compiled(*inputs), model(*inputs))

    (report,) = reports
    assert not report.native_nodes
    (part,) = report.partitions
    assert part.compiled and part.compiled_calls == 2 and not part.fallback_calls
    assert part.kernel_count == 2 and not part.fusion_decision.accepted


def _independent_groups(x, y):
    return torch.relu(torch.cat((x, y), dim=1)), torch.relu(x + y) * y


def test_partial_fusion_preserves_only_schedulable_groups():
    graph = semantics.trace(torch.fx.symbolic_trace(_independent_groups), (torch.randn(7, 65),) * 2)
    _, groups = plan(graph, Policy(inline=True))
    assert [[v.op for v in g.nodes] for g in groups] == [["cat"], ["relu"], ["add", "relu", "mul"]]
    assert len(plan(graph)[1]) == 5


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target", ["ascend", pytest.param("pto", marks=pytest.mark.pto)])
def test_partial_fusion_validates_and_times_the_whole_partition(target, kernel_count_timer):
    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target=target))
    compiled = torch.compile(_independent_groups, backend=backend, fullgraph=True, dynamic=False)
    with torch.inference_mode():
        x = torch.ones(7, 65, device="npu")
        y = torch.arange(455, dtype=torch.float32, device="npu").reshape_as(x)
        for inputs in ((x, y), (-x, -y)):
            torch.testing.assert_close(compiled(*inputs), _independent_groups(*inputs), check_stride=True)
    (report,) = reports
    (part,) = report.partitions
    assert not report.native_nodes and not part.fallback_calls
    assert part.compiled_calls == 2 and part.kernel_count == 3
    assert kernel_count_timer[0][:2] == (5, 3)
    assert part.fusion_decision.accepted
