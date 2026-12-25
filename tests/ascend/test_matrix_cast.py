"""Check matrix result conversions and intermediate rounding."""

import torch
import tilelang.testing

from scripts.benchmarks.experiments import build
from tests.ascend._targets import runtime_targets
from torch_tilelang import GraphConfig, semantics
from torch_tilelang.planning import Policy, plan


@tilelang.testing.requires_ascend
@runtime_targets
def test_matrix_cast_chain_keeps_both_rounding_steps(target):
    def model(x, w):
        return torch.bmm(x, w).half().bfloat16().float()

    x = torch.zeros(2, 3, 11, device="npu")
    x[:, :, 0] = 1
    w = torch.zeros(2, 11, 17, device="npu")
    # The first rounding produces an exact BF16 tie that rounds down to one.
    w[:, 0, :] = 1 + 2**-8 + 2**-13
    runner = build(torch.fx.symbolic_trace(model), (x, w), GraphConfig(target=target), fused=True)
    assert runner.kernel_count == 1
    for value in (w, -w, w * 65536):
        result = runner(x, value)
        torch.testing.assert_close(result, model(x, value), rtol=0, atol=0, check_stride=True)


def test_matrix_cast_preserves_an_observed_product():
    def model(x, w):
        y = torch.nn.functional.linear(x, w)
        return y, y.bfloat16().float()

    args = (torch.randn(3, 17), torch.randn(21, 17))
    graph = semantics.trace(torch.fx.symbolic_trace(model), args)
    _, groups = plan(graph, Policy(inline=True))
    assert [tuple(v.op for v in g.nodes) for g in groups] == [("mm",), ("cast", "cast")]


def test_matrix_cast_compares_only_distinct_materializations():
    from torch_tilelang.device import Schedule
    from torch_tilelang.optimizer import _identity, _strategies

    args = (torch.randn(3, 17), torch.randn(21, 17))
    for model, counts in (
        (lambda x, w: torch.nn.functional.linear(x, w).bfloat16(), [1, 2]),
        (lambda x, w: torch.nn.functional.linear(x, w).bfloat16().float(), [1, 2, 3]),
        (lambda x, w: (torch.nn.functional.linear(x, w), x.bfloat16()), [2]),
    ):
        graph = semantics.trace(torch.fx.symbolic_trace(model), args)
        plans = [plan(graph)[1], *(plan(graph, policy)[1] for policy, _ in _strategies(graph, Schedule()))]
        distinct = {_identity(groups) for groups in plans}
        assert sorted(map(len, distinct)) == counts
