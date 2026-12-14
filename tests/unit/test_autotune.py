"""Device-only tuning with deterministic synthetic timing and real Relax lowering."""

from types import SimpleNamespace

import pytest
import torch

from torch_tilelang import GraphConfig, fx_to_relax
from torch_tilelang import autotune as at
from torch_tilelang.compat.profiler import _kernel_samples
from torch_tilelang.errors import MeasurementUnavailableError
from torch_tilelang.fusion import FusionDecision, GraphValidationError


def test_three_way_trace_uses_variable_kernel_counts_and_rotates_start():
    events = [dict(pid=4, name="process_name", args={"name": "Ascend Hardware"})]
    counts = [3, 2, 1]
    for order in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
        for index in order:
            for _ in range(2):
                for i in range(counts[index]):
                    events.append(dict(pid=4, tid=1, ph="X", name=f"k{index}.{i}", ts=len(events)*20,
                                       dur=index + 2, args={"Task Type": "KERNEL_AIV"}))
    assert _kernel_samples(events, counts, 3, 2) == ((0.006,)*3, (0.006,)*3, (0.004,)*3)
    with pytest.raises(MeasurementUnavailableError):
        _kernel_samples(events[:-1], counts, 3, 2)


def test_only_horizontal_functions_get_overrides():
    def model(idx, off, a, b):
        x = torch.nn.functional.embedding_bag(idx, a, off, mode="sum")
        y = torch.nn.functional.embedding_bag(idx, b, off, mode="sum")
        return x + y

    args = (torch.arange(4), torch.arange(4), torch.randn(5, 4), torch.randn(5, 4))
    mod = fx_to_relax(torch.fx.symbolic_trace(model), args, fuse_bags=True)
    tuned = at.schedule_module(mod, {"tl.bag_group": None}, at.Schedule(2, 1, 64))
    assert tuned["grouped_embedding_bag"].attrs["tl.horizontal_threads"] == 64
    assert not mod["grouped_embedding_bag"].attrs.get("tl.horizontal_threads")
    assert all(not f.attrs or not f.attrs.get("tl.horizontal_cores") for gv, f in tuned.functions.items()
               if gv.name_hint != "grouped_embedding_bag")


def test_prefer_default_inside_noise_and_require_acceptance():
    def trial(time, valid=True):
        return FusionDecision(valid, "", candidate_device_ms=(time,)*3)
    assert at._winner([trial(10), trial(9.9), trial(6, False)], 0.02) == 0
    assert at._winner([trial(10), trial(9.5)], 0.02) == 1
    assert at._winner([trial(8, False)], 0.02) is None


def test_cache_hit_is_remeasured_and_slow_hit_triggers_search(monkeypatch):
    at._cache.clear()
    default = at.Schedule(6, 16, 128)
    config = GraphConfig()
    args = (torch.ones(2),)
    calls = []
    built = []

    def runner(choice):
        return SimpleNamespace(mod=SimpleNamespace(script=lambda: "graph"), kernel_count=2, has_transpose_views=False, choice=choice)

    def compile_variant(choice):
        built.append(choice)
        return runner(choice), ("group",)

    def measure(runners, *unused):
        calls.append(len(runners))
        return [(10.,)*3] + [
            ((12. if len(calls) == 3 else 5.) if r.choice.width == 3 else 8.,)*3
            for r in runners[1:]
        ]

    monkeypatch.setattr(at, "measure_kernel_plans", measure)
    monkeypatch.setattr(at, "validate_runner", lambda *a, **kw: None)

    def run(inputs):
        result, _ = at.tune(runner(None), runner(default), ("group",), inputs, config, None, default, compile_variant)
        assert result.runner.choice.width == 3
        return result.fusion_decision.reason

    assert "search" in run(args)
    assert "cache hit" in run(args)
    assert "search" in run(args)
    assert "search" in run((torch.ones(3),))
    assert calls == [6, 2, 2, 6, 6]
    assert sum(s.width == 3 for s in built) == 4


def test_invalid_variants_excluded_and_device_fault_propagates(monkeypatch):
    at._cache.clear()
    default = at.Schedule(4, 32, 128)
    runner = SimpleNamespace(mod=SimpleNamespace(script=lambda: "graph"), kernel_count=1, has_transpose_views=False)

    def compile_variant(choice):
        if choice.width == 2:
            raise ValueError("does not compile")
        return "invalid", ()

    def validate(candidate, *a, **kw):
        if candidate == "invalid":
            raise GraphValidationError("bad result")

    def measure(runners, *unused):
        assert runners == [runner, runner]
        raise RuntimeError("device error")

    monkeypatch.setattr(at, "measure_kernel_plans", measure)
    monkeypatch.setattr(at, "validate_runner", validate)
    with pytest.raises(RuntimeError, match="device error"):
        at.tune(runner, runner, (), (torch.ones(2),), GraphConfig(), None, default, compile_variant)


@pytest.mark.parametrize("intermediate,expected,base_ms", [(8, "fused", 8), (9.9, "base", 10)])
def test_single_trace_keeps_two_stage_thresholds(intermediate, expected, base_ms):
    from torch_tilelang.fusion import KernelComparison, SelectedRunner

    selected = SelectedRunner("base", FusionDecision(False, "baseline"))
    stage = KernelComparison(selected, "fused")
    args = (torch.ones(1),)
    def measure(runners, inputs, device, repeats):
        assert runners == ["base", "fused", "trial"]
        return [(10,) * repeats, (intermediate,) * repeats, (7,) * repeats]

    samples = stage.measure(["trial"], args, GraphConfig(), measure)
    assert samples == ((base_ms,) * 3, (7,) * 3)
    assert stage.finish(args, GraphConfig()).runner == expected
    assert stage.candidate is None


def test_disk_hit_compiles_only_requested_schedule_and_profiles_once(monkeypatch):
    from torch_tilelang.fusion import KernelComparison, SelectedRunner

    at._cache.clear()
    default = at.Schedule(6, 16, 128)
    cached = at.Schedule(3, 16, 128)
    plan = at.LoweredPlan(SimpleNamespace(script=lambda: "sample"), GraphConfig())
    args = (SimpleNamespace(device=SimpleNamespace(type="npu")),)
    baseline = SimpleNamespace(kernel_count=6, has_transpose_views=False)
    intermediate = SimpleNamespace(kernel_count=4)
    trial = SimpleNamespace(kernel_count=3)
    stage = KernelComparison(SelectedRunner(baseline, FusionDecision(False, "baseline")), intermediate)
    compiled, checked, traces = [], [], []

    def compile_variant(schedule):
        compiled.append(schedule)
        return trial, ("split",)

    def profile(runners, *args, **kwargs):
        traces.append(runners)
        return [(10,)*3, (8,)*3, (7,)*3]

    monkeypatch.setattr(at, "_key", lambda *_: "cache-hit")
    monkeypatch.setattr(at.schedule_cache, "lookup", lambda *_: (3, 16, 128, 0))
    monkeypatch.setattr(at.schedule_cache, "cache_path", lambda: "test")
    monkeypatch.setattr(at, "measure_kernel_plans", profile)
    monkeypatch.setattr(at, "validate_runner", lambda runner, *args, **kw: checked.append(runner))
    result, labels = at.tune(baseline, plan, (), args, GraphConfig(), None, default, compile_variant, comparison=stage)
    assert compiled == [cached]
    assert checked == [trial]
    assert traces == [[baseline, intermediate, trial]]
    assert labels == ("split",)
    assert result.runner is trial
    assert stage.selected.runner is intermediate
    assert result.fusion_decision.baseline_device_ms == (8,)*3


def test_combined_measurement_retains_first_stage_when_tuning_loses(monkeypatch):
    from torch_tilelang.fusion import KernelComparison, SelectedRunner

    at._cache.clear()
    baseline = SimpleNamespace(kernel_count=6, has_transpose_views=False)
    intermediate = SimpleNamespace(kernel_count=4)
    trial = SimpleNamespace(kernel_count=3, mod=SimpleNamespace(script=lambda: "no-win"))
    stage = KernelComparison(SelectedRunner(baseline, FusionDecision(False, "baseline")), intermediate)
    monkeypatch.setattr(at, "validate_runner", lambda *args, **kwargs: None)
    monkeypatch.setattr(at, "measure_kernel_plans", lambda runners, *args: [(10,)*3, (8,)*3] + [(7.9,)*3]*(len(runners)-2))
    args = (torch.ones(1),)
    result, _ = at.tune(baseline, trial, (), args, GraphConfig(), None, at.Schedule(4, 32, 128),
                        lambda _: (trial, ()), comparison=stage)
    assert not result.fusion_decision.accepted
    assert stage.finish(args, GraphConfig()).runner is intermediate


def test_pending_fusion_without_horizontal_trials_is_measured_once(monkeypatch):
    from torch_tilelang.compat import profiler
    from torch_tilelang.fusion import KernelComparison, SelectedRunner

    calls = []
    def measure(runners, *args):
        calls.append(runners)
        return [(10,)*3, (8,)*3]

    monkeypatch.setattr(profiler, "measure_kernel_plans", measure)
    stage = KernelComparison(SelectedRunner("base", FusionDecision(False, "baseline")), "fused", "unsupported")
    for _ in range(2):
        result = stage.finish((torch.ones(1),), GraphConfig())
        assert result.runner == "fused"
        assert "unsupported" in result.fusion_decision.reason
    assert calls == [["base", "fused"]]


@pytest.mark.parametrize("times,clear", [
    ((7, 7, 7), True), ((7, 7.5, 7), False), ((9.4, 9.4, 9.4), False), ((11, 11, 11), False),
])
def test_only_stable_clear_cache_wins_can_stop_sampling(times, clear):
    assert at._clear_cache_win([(12,)*3, (10,)*3, times], GraphConfig()) is clear


def test_resource_recovery_halves_until_viable_and_reuses_disk_choice(monkeypatch, tmp_path):
    at._cache.clear()
    monkeypatch.setenv("TORCH_TILELANG_AUTOTUNE_CACHE", str(tmp_path / "schedule.db"))
    monkeypatch.setattr(at, "_key", lambda *_: "limited")
    monkeypatch.setattr(at, "validate_runner", lambda *a, **kw: None)
    monkeypatch.setattr(at, "measure_kernel_plans", lambda runners, *args: [(10,)*3, (7,)*3])
    args = (SimpleNamespace(device=SimpleNamespace(type="npu")),)
    base = SimpleNamespace(has_transpose_views=False)
    plan = at.LoweredPlan(None, GraphConfig())
    compiled = []

    def build(schedule):
        compiled.append(schedule.width)
        if schedule.width > 3:
            raise ValueError("resource limit")
        return SimpleNamespace(kernel_count=2), ("split",)

    def run():
        result, _ = at.tune(base, plan, (), args, plan.config, None, at.Schedule(17, 32, 128), build)
        return result.fusion_decision.reason

    assert "search chose w3" in run()
    assert compiled[-2:] == [5, 3]
    at._cache.clear()
    compiled.clear()
    assert "disk cache hit chose w3" in run()
    assert compiled == [3]


def test_bag_search_covers_scalar_and_vector_threads_and_respects_pinned_width():
    default = at.Schedule(4, 32, 128, 4)
    choices = list(at.search_space(default))
    assert choices[0] == default
    assert len(choices) == len(set(choices)) == 9
    for lanes in (1, 4):
        for threads in (64, 128, 256):
            assert at.Schedule(4, 32, threads, lanes) in choices
    assert at.Schedule(4, 16, 128, 4) in choices
    assert all(s.vector_width == 4 for s in at.search_space(default, auto_vector=False))
    assert all(s.vector_width == 1 for s in at.search_space(at.Schedule(4, 32, 128, 1)))


def test_horizontal_rules_isolate_vector_capabilities_in_one_plan():
    from tilelang import tvm

    gm = torch.fx.symbolic_trace(lambda x: torch.relu(x))
    mod = fx_to_relax(gm, (torch.ones(4),))
    func = mod["relu"]
    mod["wide"] = func.with_attr("test.wide", 2)
    mod["narrow"] = func.with_attr("test.narrow", 3)
    mod["plain"] = func.with_attr("test.plain", 2)
    rules = {
        "test.wide": lambda f, requested: requested or 4,
        "test.narrow": lambda f, requested: 1,
        "test.plain": None,
    }
    assert at.group_vector_width(mod, rules, 0) == 4
    assert at.group_vector_width(mod, rules, 1) == 1
    assert at.group_vector_width(mod, {"test.plain": None}, 0) == 0
    tuned = at.schedule_module(mod, rules, at.Schedule(3, 16, 64, 4))
    assert tuned["wide"].attrs["tl.horizontal_vector_width"] == 4
    assert tuned["narrow"].attrs["tl.horizontal_vector_width"] == 1
    assert tuned["plain"].attrs["tl.horizontal_threads"] == 64
    assert "tl.horizontal_vector_width" not in tuned["plain"].attrs
    assert tvm.ir.structural_equal(tuned["relu"], func)
    assert "tl.horizontal_threads" not in mod["wide"].attrs
