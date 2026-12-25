"""Keep launch selection, graph fusion and subsequent trials on one capture."""

from types import SimpleNamespace

import pytest
import torch

from torch_tilelang.compat import profiler
from torch_tilelang.errors import MeasurementUnavailableError
from torch_tilelang.fusion import FusionDecision, KernelComparison, SelectedRunner


def _compare(base, fused=None):
    stage = KernelComparison(SelectedRunner(base, FusionDecision(False, "baseline")))
    if fused is not None:
        stage.fusions.append((fused, None))
    return stage


@pytest.mark.parametrize("fused_ms,expected", [(6., "fused"), (7.9, "base")])
def test_fusion_compares_the_best_validated_schedule_of_each_graph(fused_ms, expected):
    base, fused, alt_base, alt_fused = [lambda x: x.clone() for _ in range(4)]
    variants = {base: alt_base, fused: alt_fused}
    args = (torch.arange(4.),)
    stage = _compare(base, fused)
    stage.add_schedules(SimpleNamespace(alternative=variants.get, schedule_groups=lambda _: {}), torch.clone, args)

    def measure(runners, inputs, device, repeats):
        assert runners == [base, fused, alt_base, alt_fused, "trial"]
        return [(t,) * repeats for t in (10., 12., 8., fused_ms, 4.)]

    winner, trial = stage.measure(["trial"], args, measure)
    selected = stage.finish(args)
    assert selected.runner is (alt_fused if expected == "fused" else alt_base)
    assert selected.fusion_decision.baseline_device_ms == (8.,) * 3
    assert selected.fusion_decision.candidate_device_ms == (fused_ms,) * 3
    assert winner == ((fused_ms if expected == "fused" else 8.),) * 3
    assert trial == (4.,) * 3


def test_single_kernel_schedule_fallback_does_not_mask_runtime_error(monkeypatch):
    args = (torch.arange(4.),)

    def unavailable(*args):
        raise MeasurementUnavailableError("no timer")

    monkeypatch.setattr(profiler, "measure_kernel_plans", unavailable)
    stage = _compare(torch.clone)
    stage.add_schedules(SimpleNamespace(alternative=lambda r: torch.clone, schedule_groups=lambda _: {}), torch.clone, args)
    assert stage.finish(args).runner is torch.clone
    assert not stage.alternatives

    def broken(x):
        raise RuntimeError("device execution failed")

    with pytest.raises(RuntimeError, match="device execution failed"):
        stage.add_schedules(SimpleNamespace(alternative=lambda r: broken), torch.clone, args)


def test_invalid_alternative_never_reaches_measurement(monkeypatch):
    args = (torch.arange(4.),)
    stage = _compare(torch.clone)
    stage.add_schedules(SimpleNamespace(alternative=lambda r: torch.neg), torch.clone, args)
    monkeypatch.setattr(profiler, "measure_kernel_plans", lambda *a: pytest.fail("invalid plan was timed"))
    assert stage.finish(args).runner is torch.clone


def test_mixed_schedule_groups_repeated_launches_and_preserves_other_kernels():
    from torch_tilelang.fusion import _preferred_kernels

    # The first kernel is launched twice. Its cumulative time improves even
    # though one occurrence is slower. The second kernel should not switch.
    groups = {17: [0, 2], 23: [1]}
    base = [(10.,) * 3, (2.,) * 3, (1.,) * 3]
    alt = [(5.,) * 3, (4.,) * 3, (2.,) * 3]
    assert _preferred_kernels(groups, base, alt) == {17}
    assert _preferred_kernels(groups, alt, base) == {23}


def test_independent_schedules_compete_against_the_same_validated_graph():
    def base(x):
        return x.clone()

    both, first, second = [lambda x: x.clone() for _ in range(3)]
    variants = {frozenset({1, 2}): both, frozenset({1}): first, frozenset({2}): second}

    def alternative(runner, choices=(1, 2)):
        assert runner is base
        return variants[frozenset(choices)]

    pool = SimpleNamespace(alternative=alternative, schedule_groups=lambda _: {1: [0], 2: [1]})
    args = (torch.arange(4.),)
    stage = _compare(base)
    stage.add_schedules(pool, torch.clone, args)

    def measure(runners, inputs, device, repeats):
        assert runners == [base, both, first, second]
        return [(t,) * repeats for t in (10., 9., 8.7, 11.)]

    winner, = stage.measure([], args, measure)
    assert stage.finish(args).runner is first and winner == (8.7,) * 3


def test_many_independent_schedules_only_propose_one_validated_mix(monkeypatch):
    args = (torch.arange(4.),)
    groups = {1: [0], 2: [1], 3: [2]}
    proposals = []

    def alternative(runner, choices=None):
        proposals.append(choices)
        # Reject the composition if the combined output contract fails.
        return torch.neg if choices else torch.clone

    def pilot(plans, *args, **kwargs):
        assert len(plans) == 2
        return profiler.KernelCapture((), (), (
            ((2.,)*3, (1.,)*3, (2.,)*3), ((1.,)*3, (2.,)*3, (1.,)*3),
        ))

    monkeypatch.setattr(profiler, "capture_kernel_plans", pilot)
    stage = _compare(torch.clone)
    stage.add_schedules(SimpleNamespace(alternative=alternative, schedule_groups=lambda _: groups), torch.clone, args)
    assert proposals == [None, {1, 3}]
    assert stage.alternatives == [(0, torch.clone)]


def test_equivalent_launches_use_noise_margin_but_graph_changes_require_full_gain():
    from torch_tilelang.fusion import _kernel_decision

    base = (10.,) * 3
    faster = (9.6, 9.7, 9.6)
    assert _kernel_decision(base, faster, same_graph=True).accepted
    assert not _kernel_decision(base, faster).accepted
    assert not _kernel_decision(base, (9.6, 9.9, 9.6), same_graph=True).accepted


@pytest.mark.parametrize("first,second,winner", [(7., 8., "first"), (7., 6.9, "second"), (9.8, 9.9, "base")])
def test_independent_fusion_retries_share_the_same_unfused_baseline(first, second, winner):
    stage = _compare("base")
    stage.fusions.extend([("first", "group A"), ("second", "group B")])

    def measure(runners, inputs, device, repeats):
        assert runners == ["base", "first", "second", "trial"]
        return [(t,) * repeats for t in (10., first, second, 4.)]

    args = (torch.arange(4.),)
    best, trial = stage.measure(["trial"], args, measure)
    selected = stage.finish(args)
    assert selected.runner == winner
    assert selected.fusion_decision.baseline_device_ms == (10.,) * 3
    assert best == ({"first": first, "second": second, "base": 10.}[winner],) * 3
    assert trial == (4.,) * 3
