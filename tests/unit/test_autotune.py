"""Compare successful candidates even if the preferred variant failed."""

from types import SimpleNamespace

import pytest
import torch

from torch_tilelang import optimizer, semantics
from torch_tilelang.compat import profiler
from torch_tilelang.device import Schedule
from torch_tilelang.errors import MeasurementUnavailableError
from torch_tilelang.planning import plan, Policy
from torch_tilelang.selection import FusionDecision


def _plans():
    gm = torch.fx.symbolic_trace(lambda x: (x + 1).relu())
    graph = semantics.trace(gm, [torch.ones(8)])

    def runner(fuse):
        _, groups = plan(graph, Policy(inline=fuse))
        return SimpleNamespace(program=SimpleNamespace(groups=groups), kernel_count=len(groups))

    base = runner(False)
    return optimizer.Result(base, FusionDecision(False, "baseline"), baseline=base), [base, runner(True), runner(True)]


@pytest.mark.parametrize(
    "one,two,pick",
    [
        ((99, 96, 90), (97, 96, 90), 0),
        ((94, 94, 94), (80, 80, 100), 1),
        ((87, 87, 87), (85, 85, 85), 2),
    ],
)
def test_best_passing_plan_is_revalidated(monkeypatch, tmp_path, one, two, pick):
    result, runners = _plans()
    monkeypatch.setenv("TORCH_TILELANG_AUTOTUNE_CACHE", str(tmp_path / "hints"))
    monkeypatch.setattr(profiler, "measure_kernel_plans", lambda *args: [(100,) * 3, one, two])
    optimizer._select(result, list(enumerate(runners)), (), None, "group")
    assert result.runner is runners[pick]
    assert len(result.trials) == 2 and result.decision.accepted == bool(pick)


def test_unavailable_trace_preserves_baseline(monkeypatch):
    def busy(*args):
        raise MeasurementUnavailableError("active")

    result, runners = _plans()
    monkeypatch.setattr(profiler, "measure_kernel_plans", busy)
    optimizer._select(result, list(enumerate(runners)), (), None, None)
    assert result.runner is result.baseline and not result.decision.accepted


def test_small_single_map_has_no_alternate_schedule():
    gm = torch.fx.symbolic_trace(lambda x: x.relu())
    graph = semantics.trace(gm, [torch.ones(8)])
    plans = {(optimizer._identity(plan(graph, p)[1]), schedule) for p, schedule in optimizer._strategies(graph, Schedule())}
    assert len(plans) == 1


@pytest.mark.parametrize("cores", [4, 16, 56])
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_extra_occupancy_requires_two_waves_of_vector_work(cores, delta):
    schedule = Schedule(cores=cores)
    count = 2 * cores * schedule.width * schedule.threads + delta
    gm = torch.fx.symbolic_trace(lambda x: (x + 1).relu())
    graph = semantics.trace(gm, [torch.empty(count)])
    proposals = {s.threads for _, s in optimizer._strategies(graph, schedule)}
    assert proposals == ({256, 512} if delta >= 0 else {256})
