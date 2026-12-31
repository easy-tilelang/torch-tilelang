"""Validate materialization cuts and reconstruction independently of device availability."""

import pytest
import torch

from torch_tilelang import build_runner, fx_to_relax, semantics
from torch_tilelang.ir import leaves
from torch_tilelang.planning import Policy, plan
from tests.unit._helpers import _kernel


def test_deep_shared_chain_exports_and_runs_without_recursive_planning():
    def chain(x):
        start = x.relu()
        x = start
        for _ in range(1100):
            x = x.relu()
        return x, start

    x = torch.randn(4, 32)
    mod = fx_to_relax(torch.fx.symbolic_trace(chain), (x,), fuse_normalization=True)
    runner = build_runner(mod, kernel_compiler=lambda *_: lambda src, dst: dst.copy_(src.relu()))
    assert runner.kernel_count == 1101
    torch.testing.assert_close(runner(x), chain(x))


def realize(graph, groups, inputs):
    values = dict(zip(graph.inputs, inputs, strict=True))
    for g in groups:
        assert all(x in values for x in g.inputs)
        args = [values[x] for x in g.inputs]
        out = [torch.empty(v.spec.shape, dtype=v.spec.torch_dtype) for v in g.outputs]
        _kernel(g)(*args, *out)
        values.update(zip(g.outputs, out, strict=True))
    return [values[v] for v in leaves(graph.outputs)]


@pytest.mark.parametrize("size", [1, 7, 65, 1024])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "fn,before,after",
    [
        (lambda x, y: torch.relu(x + y) * y, 3, 1),
        (lambda x, y: ((x * y).sum(-1) + 1).rsqrt(), 4, 1),
        (lambda x, y: ((x + y).relu(), (x - y).sigmoid()), 4, 1),
        (lambda x, y: ((x + y).relu(), (x * y).sum(-1)), 4, 2),
        (lambda x, y: (torch.cat((x, y), dim=1).relu(), torch.relu(x + y) * y), 5, 3),
    ],
)
def test_materialized_values(fn, before, after, dtype, size):
    args = tuple(torch.rand(7, size, dtype=dtype) for _ in range(2))
    gm = torch.fx.symbolic_trace(fn)
    graph = semantics.trace(gm, args)
    _, baseline = plan(graph)
    optimized, groups = plan(graph, Policy(inline=True, parallel_maps=True))
    assert (len(baseline), len(groups)) == (before, after)
    for inputs in (args, args[::-1]):
        expected = list(leaves(fn(*inputs)))
        torch.testing.assert_close(realize(graph, baseline, inputs), expected)
        torch.testing.assert_close(realize(optimized, groups, inputs), expected)
    assert plan(graph)[1] == baseline


def test_multi_consumer_result_stays_live_and_is_not_recomputed():
    def fn(x, y):
        shared = x + y
        return shared, shared.relu(), shared * y, shared

    args = (torch.randn(3, 5), torch.randn(3, 5))
    graph = semantics.trace(torch.fx.symbolic_trace(fn), args)
    graph, groups = plan(graph, Policy(inline=True, parallel_maps=True))
    assert len(groups) == 2
    assert sum(v.op == "add" for g in groups for v in g.nodes) == 1
    actual = realize(graph, groups, args)
    assert actual[0] is actual[-1]
    torch.testing.assert_close(actual, list(fn(*args)))


@pytest.mark.parametrize(
    "dag",
    [
        lambda x, y: ((x + y).relu(), (x - y).relu().sigmoid()),
        lambda x, y: (x.relu().exp(), y.sigmoid().exp()),
        lambda x, y: (x + y).relu() + ((x - y).sigmoid() * y).relu(),
    ],
)
def test_independent_sibling_fusion_never_reorders_a_dependency(dag):
    args = (torch.randn(4, 16), torch.randn(4, 16))
    graph = semantics.trace(torch.fx.symbolic_trace(dag), args)
    graph, groups = plan(graph, Policy(inline=True, parallel_maps=True))
    torch.testing.assert_close(realize(graph, groups, args), list(leaves(dag(*args))))
