"""Repeated divide-by-sum rewrites must preserve every dataflow dependency."""

import pytest
import torch
from torch import fx

from torch_tilelang import fx_to_relax
from torch_tilelang.fusion import kernel_count
from torch_tilelang.ops.normalization import MARKER, MAX_STEPS, chains, match_normalization
from torch_tilelang.schedules.ascend import UnsupportedScheduleError, schedule_primfunc


def _import(fn, shape, dtype=torch.float32):
    return fx_to_relax(fx.symbolic_trace(fn), [torch.rand(shape, dtype=dtype)], fuse_normalization=True)


def _marked(mod):
    return [f for f in mod.functions.values() if f.attrs is not None and MARKER in f.attrs]


@pytest.mark.parametrize("shape,first,steps", [((3, 5), -1, 2), ((3, 2, 8, 3), 2, 7), ((2, 3, 4, 4), -2, 39)])
def test_alternating_normalization(shape, first, steps):
    other = -2 if first == -1 else -1

    def fn(x):
        for n in range(steps):
            x = x / (torch.sum(x, dim=first if n % 2 == 0 else other, keepdim=True) + 1e-6)
        return x

    mod = _import(fn, shape)
    assert kernel_count(mod) == 1
    func, = _marked(mod)
    assert match_normalization(func) == (shape, first if first < 0 else first - len(shape), steps, pytest.approx(1e-6))
    assert schedule_primfunc(func).attrs["tl.graph_schedule"] == "alternating_normalization"
    for bad in (
        func.with_attr(MARKER, steps + 1), func.with_attr("tl.first_axis", other),
        func.with_attr("tl.epsilon", 0.5), func.with_attr("tl.indexed_dot", 1),
    ):
        with pytest.raises(UnsupportedScheduleError):
            schedule_primfunc(bad)


def test_normalization_rejects_unproven_patterns():
    def fn(x):
        x = x / (x.sum(-1, True) + 0.5)
        return x / (x.sum(-2, True) + 0.5)

    def fanout(x):
        y = x / (x.sum(-1, True) + 0.5)
        return y, y / (y.sum(-2, True) + 0.5)

    def different_input(x):
        y = x / (x.sum(-1, True) + 0.5)
        return y / (x.sum(-2, True) + 0.5)

    def different_offset(x):
        x = x / (x.sum(-1, True) + 0.25)
        return x / (x.sum(-2, True) + 0.5)

    def same_axis(x):
        x = x / (x.sum(-1, True) + 0.5)
        return x / (x.sum(2, True) + 0.5)

    for pattern in (fanout, different_input, different_offset, same_axis):
        assert not _marked(_import(pattern, (2, 3, 4)))
    for shape in ((1, 3), (3, 9), (5, 7)):
        assert not _marked(_import(fn, shape))
    assert not _marked(_import(fn, (2, 4, 4), torch.bfloat16))


@pytest.mark.parametrize("epsilon", [0, -1, 1e-50, float("inf"), float("nan")])
def test_invalid_normalization_offset(epsilon):
    def fn(x):
        x = x / (x.sum(-2, True) + epsilon)
        return x / (x.sum(-1, True) + epsilon)

    assert not chains(fx.symbolic_trace(fn).graph.nodes)


def test_long_normalization_splits_at_group_limit():
    def fn(x):
        for i in range(MAX_STEPS + 2):
            x = x / (x.sum(-1 - i % 2, True) + 0.25)
        return x

    first, second = chains(fx.symbolic_trace(fn).graph.nodes).values()
    assert (len(first), len(second)) == (MAX_STEPS, 2)
    assert second[0].source is first[-1].result
