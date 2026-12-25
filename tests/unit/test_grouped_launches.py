"""Grouped sums must preserve table ownership and live per-invocation indices."""

from types import SimpleNamespace

import pytest
import torch

from scripts import benchmark_grouped_launches as benchmark
from torch_tilelang import fx_to_relax, semantics
from torch_tilelang.device import Schedule, emit
from torch_tilelang.exchange import read
from torch_tilelang.planning import Policy, plan
from tests.unit.test_fusion import realize


def _four(a, b, c, d, e, f, g, h, i, j, k, last):
    return benchmark.sums(a, b, c, d, e, f, g, h, i, j, k, last)


def _fixed_launches(args):
    graph = semantics.trace(torch.fx.symbolic_trace(_four), args)
    launches = {}
    for name, width in benchmark._WIDTHS.items():
        _, groups = plan(graph, Policy(bags=width))
        launches[name] = [(SimpleNamespace(prim_func=emit(group, Schedule(cores=56))), ()) for group in groups]
    return launches


@pytest.mark.parametrize("bags,cores,threads", [(1, 1, 32), (16, 1, 64), (128, 2, 256)])
def test_fixed_comparison_reports_actual_grid_and_simt_width(bags, cores, threads):
    groups = _fixed_launches(benchmark.make_inputs("cpu", bags, shared=True))
    assert benchmark.fixed_schedule(groups) == {"cores_per_table": cores, "threads": threads, "vector_width": 4}


@pytest.mark.parametrize("bags", [65, 1024])
def test_fixed_comparison_rejects_shared_cores_and_saturation(bags):
    groups = _fixed_launches(benchmark.make_inputs("cpu", bags, shared=False))
    with pytest.raises(ValueError, match="Unequal"):
        benchmark.fixed_schedule(groups)


def test_fixed_comparison_rejects_mixed_vector_widths_on_equal_grids():
    inputs = list(benchmark.make_inputs("cpu", 1, shared=False))
    inputs[1] = torch.randn(inputs[1].size(0), 7)
    with pytest.raises(ValueError, match="Unequal"):
        benchmark.fixed_schedule(_fixed_launches(inputs))


@pytest.mark.parametrize("width", [1, 2, 3, 4, 16])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("bags", [1, 7, 128])
def test_live_grouped_outputs(bags, shared, width):
    args = benchmark.make_inputs("cpu", bags, shared)
    gm = torch.fx.symbolic_trace(_four)
    graph, groups = plan(semantics.trace(gm, args), Policy(bags=width))
    expected = (4 + width - 1) // width
    assert len(groups) == expected
    program = read(fx_to_relax(gm, args, fuse_bags=True, horizontal_capacity=width))
    assert len(program.groups) == len(groups)
    for _ in range(2):
        actual = realize(graph, groups, args)
        assert len({v.data_ptr() for v in actual}) == 4
        torch.testing.assert_close(tuple(actual), benchmark.sums(*args))
        args[0].random_(0, args[1].size(0))
        args[1].add_(1)


def test_dependent_bags_require_separate_launches():
    def model(i, t, o):
        output = torch.nn.functional.embedding_bag(i, t, o, mode="sum")
        return torch.nn.functional.embedding_bag(i, output, o, mode="sum")

    args = (torch.tensor([0, 1]), torch.randn(4, 7), torch.tensor([0, 1]))
    graph, groups = plan(semantics.trace(torch.fx.symbolic_trace(model), args), Policy(bags=4))
    assert len(groups) == 2
    torch.testing.assert_close(realize(graph, groups, args)[0], model(*args))
