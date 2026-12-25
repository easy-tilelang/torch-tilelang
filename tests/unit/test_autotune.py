"""Device-only tuning with deterministic synthetic timing and real Relax lowering."""

from collections import OrderedDict
from dataclasses import astuple
from types import SimpleNamespace

import pytest
import torch
from tilelang import tvm

from torch_tilelang import GraphConfig, fx_to_relax
from torch_tilelang import autotune as at
from torch_tilelang.compat.profiler import _kernel_samples
from torch_tilelang.errors import MeasurementUnavailableError
from torch_tilelang.fusion import FusionDecision, GraphValidationError, KernelComparison, SelectedRunner
from torch_tilelang.runtime import KernelPool


@pytest.fixture(autouse=True)
def isolate_cache(monkeypatch):
    monkeypatch.setattr(at, "_cache", OrderedDict())
    monkeypatch.setenv("TORCH_TILELANG_AUTOTUNE_CACHE", "")


def _comparison(baseline, candidate=None):
    stage = KernelComparison(SelectedRunner(baseline, FusionDecision(False, "baseline")))
    if candidate is not None:
        stage.fusions.append((candidate, None))
    return stage


def test_three_way_trace_uses_variable_kernel_counts_and_rotates_start():
    events = [dict(pid=4, name="process_name", args={"name": "Ascend Hardware"})]
    counts = [3, 2, 1]
    for order in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
        for index in order:
            for _ in range(2):
                for i in range(counts[index]):
                    events.append(dict(pid=4, tid=1, ph="X", name=f"k{index}.{i}", ts=len(events)*20,
                                       dur=index + 2, args={"Task Type": "KERNEL_AIV"}))
    assert _kernel_samples(events, counts, 3, 2).samples == ((0.006,)*3, (0.006,)*3, (0.004,)*3)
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
    plan = at.LoweredPlan(tvm.IRModule(), GraphConfig(), at.Schedule(6, 16, 128))
    args = (torch.ones(2),)
    calls = []
    built = []

    def compile_variant(choice):
        built.append(choice)
        return SimpleNamespace(kernel_count=2, choice=choice), ("group",)

    def measure(runners, *unused, accept_short=None):
        assert bool(accept_short) == (len(runners) == 2)
        calls.append(len(runners))
        return [(10.,)*3] + [
            ((12. if len(calls) == 3 else 5.) if r.choice.width == 3 else 8.,)*3
            for r in runners[1:]
        ]

    monkeypatch.setattr(at, "measure_kernel_plans", measure)
    monkeypatch.setattr(at, "validate_runner", lambda *a, **kw: None)

    def run(inputs):
        result, _ = at.tune(plan, _comparison("base"), inputs, None, compile_variant)
        assert result.runner.choice.width == 3
        return result.fusion_decision.reason

    assert "search" in run(args)
    assert "cache hit" in run(args)
    assert "search" in run(args)
    assert "search" in run((torch.ones(3),))
    assert calls == [6, 3, 3, 6, 6]
    assert built.count(plan.default) == 4
    assert sum(s.width == 3 for s in built) == 4


def test_invalid_variants_excluded_and_device_fault_propagates(monkeypatch):
    plan = at.LoweredPlan(tvm.IRModule(), GraphConfig(), at.Schedule(4, 32, 128))

    def compile_variant(choice):
        if choice == plan.default:
            return "default", ()
        if choice.width == 2:
            raise ValueError("does not compile")
        return "invalid", ()

    def validate(candidate, *a, **kw):
        if candidate == "invalid":
            raise GraphValidationError("bad result")

    def measure(runners, *unused):
        assert runners == ["base", "default"]
        raise RuntimeError("device error")

    monkeypatch.setattr(at, "measure_kernel_plans", measure)
    monkeypatch.setattr(at, "validate_runner", validate)
    with pytest.raises(RuntimeError, match="device error"):
        at.tune(plan, _comparison("base"), (torch.ones(2),), None, compile_variant)


@pytest.mark.parametrize("intermediate,expected,base_ms", [(8, "fused", 8), (9.9, "base", 10)])
def test_single_trace_keeps_two_stage_thresholds(intermediate, expected, base_ms):
    stage = _comparison("base", "fused")
    args = (torch.arange(2), torch.empty(2, 4, device="meta"))

    def measure(runners, inputs, device, repeats):
        assert runners == ["base", "fused", "trial"]
        assert device == args[1].device  # A host index vector can precede the table.
        return [(10,) * repeats, (intermediate,) * repeats, (7,) * repeats]

    samples = stage.measure(["trial"], args, measure)
    assert samples == ((base_ms,) * 3, (7,) * 3)
    assert stage.finish(args).runner == expected
    assert not stage.fusions


@pytest.mark.parametrize("default_ms,keep_cached", [(7.5, True), (7.1, False), (6., False)],
                         ids=["cached-faster", "within-noise", "default-faster"])
def test_disk_hit_compares_default_and_cached_in_one_trace(monkeypatch, tmp_path, default_ms, keep_cached):
    plan = at.LoweredPlan(tvm.IRModule(), GraphConfig(), at.Schedule(6, 16, 128))
    cached = at.Schedule(3, 16, 128)
    args = (torch.ones(2),)
    path = tmp_path / "schedules.sqlite"
    monkeypatch.setenv("TORCH_TILELANG_AUTOTUNE_CACHE", str(path))
    digest = at._key(plan, args)
    at.schedule_cache.store(path, digest, astuple(cached))
    baseline = SimpleNamespace(kernel_count=6)
    intermediate = SimpleNamespace(kernel_count=4)
    default = SimpleNamespace(kernel_count=2)
    trial = SimpleNamespace(kernel_count=3)
    stage = _comparison(baseline, intermediate)
    compiled, checked, traces = [], [], []

    def compile_variant(schedule):
        compiled.append(schedule)
        if schedule == plan.default:
            return default, ("group",)
        return trial, ("split",)

    def profile(runners, *args):
        traces.append(runners)
        return [(10,)*3, (8,)*3, (default_ms,)*3, (7,)*3]

    monkeypatch.setattr(at, "measure_kernel_plans", profile)
    monkeypatch.setattr(at, "validate_runner", lambda runner, *args, **kw: checked.append(runner))
    result, labels = at.tune(plan, stage, args, None, compile_variant, pool=KernelPool())
    assert compiled == [plan.default, cached]
    assert checked == [default, trial]
    assert traces == [[baseline, intermediate, default, trial]]
    assert labels == (("split",) if keep_cached else ("group",))
    assert result.runner is (trial if keep_cached else default)
    winner = cached if keep_cached else plan.default
    assert at._cache[path, digest] == winner
    assert at.schedule_cache.lookup(path, digest) == astuple(winner)
    assert stage.selected.runner is intermediate
    assert result.fusion_decision.baseline_device_ms == (8,)*3


@pytest.mark.parametrize("failure", ["compile", "validation"])
def test_cached_schedule_survives_unavailable_default(monkeypatch, failure):
    plan = at.LoweredPlan(tvm.IRModule(), GraphConfig(), at.Schedule(6, 16, 128))
    cached = at.Schedule(3, 16, 128)
    args = (torch.ones(2),)
    at._remember((None, at._key(plan, args)), cached)
    compiled = []

    def build(choice):
        compiled.append(choice)
        if choice == plan.default and failure == "compile":
            raise ValueError("resource limit")
        return SimpleNamespace(kernel_count=2, choice=choice), ("split",)

    def validate(runner, *args):
        if runner.choice == plan.default:
            raise GraphValidationError("bad result")

    def measure(runners, *args, accept_short):
        assert len(runners) == 2 and runners[-1].choice == cached
        assert accept_short is at._clear_win
        return [(10,)*3, (7,)*3]

    monkeypatch.setattr(at, "measure_kernel_plans", measure)
    monkeypatch.setattr(at, "validate_runner", validate)
    result, _ = at.tune(plan, _comparison("base"), args, None, build, pool=KernelPool())
    assert result.runner.choice == cached
    assert compiled == [plan.default, cached]


@pytest.mark.parametrize("unavailable", [False, True], ids=["rejected", "unavailable"])
def test_combined_measurement_retains_first_stage_when_tuning_loses(monkeypatch, unavailable):
    from torch_tilelang.compat import profiler

    plan = at.LoweredPlan(tvm.IRModule(), GraphConfig(), at.Schedule(4, 32, 128))
    baseline = SimpleNamespace(kernel_count=6)
    intermediate = SimpleNamespace(kernel_count=4)
    trial = SimpleNamespace(kernel_count=3)
    stage = _comparison(baseline, intermediate)
    monkeypatch.setattr(at, "validate_runner", lambda *args, **kwargs: None)

    def measure(runners, *args):
        assert runners[:2] == [baseline, intermediate]
        if unavailable and len(runners) > 2:
            raise MeasurementUnavailableError("incomplete trace")
        return [(10,)*3, (8,)*3] + [(7.9,)*3]*(len(runners)-2)

    monkeypatch.setattr(at, "measure_kernel_plans", measure)
    monkeypatch.setattr(profiler, "measure_kernel_plans", measure)
    args = (torch.ones(1),)
    result, _ = at.tune(plan, stage, args, None, lambda _: (trial, ()))
    assert not result.fusion_decision.accepted
    selected = stage.finish(args)
    assert selected.runner is intermediate and selected.fusion_decision.accepted
    assert selected.measurement_pending is unavailable
    if not unavailable:
        assert result.runner is intermediate


def test_pending_fusion_without_horizontal_trials_is_measured_once(monkeypatch):
    from torch_tilelang.compat import profiler

    calls = []
    def measure(runners, *args):
        calls.append(runners)
        return [(10,)*3, (8,)*3]

    monkeypatch.setattr(profiler, "measure_kernel_plans", measure)
    stage = _comparison("base")
    stage.fusions.append(("fused", "unsupported"))
    for _ in range(2):
        result = stage.finish((torch.ones(1),))
        assert result.runner == "fused"
        assert "unsupported" in result.fusion_decision.reason
    assert calls == [["base", "fused"]]


@pytest.mark.parametrize("times,clear", [
    ((7, 7, 7), True), ((7, 7.5, 7), False), ((9.4, 9.4, 9.4), False), ((11, 11, 11), False),
])
def test_only_stable_clear_cache_wins_can_stop_sampling(times, clear):
    assert at._clear_win([(12,)*3, (10,)*3, times]) is clear


def test_resource_recovery_halves_until_viable_and_reuses_disk_choice(monkeypatch, tmp_path):
    monkeypatch.setenv("TORCH_TILELANG_AUTOTUNE_CACHE", str(tmp_path / "schedule.db"))
    monkeypatch.setattr(at, "validate_runner", lambda *a, **kw: None)
    monkeypatch.setattr(at, "measure_kernel_plans", lambda runners, *args, **kwargs: [(10,)*3, (7,)*3])
    args = (torch.ones(2),)
    plan = at.LoweredPlan(tvm.IRModule(), GraphConfig(), at.Schedule(17, 32, 128))
    compiled = []

    def build(schedule):
        compiled.append(schedule.width)
        if schedule.width > 3:
            raise ValueError("resource limit")
        return SimpleNamespace(kernel_count=2), ("split",)

    def run():
        result, _ = at.tune(plan, _comparison("base"), args, None, build)
        return result.fusion_decision.reason

    assert "search chose w3" in run()
    assert compiled[-2:] == [5, 3]
    at._cache.clear()
    compiled.clear()
    assert "disk cache hit chose w3" in run()
    assert compiled == [3]


def test_bag_search_covers_scalar_and_vector_threads():
    default = at.Schedule(4, 32, 128, 4)
    choices = list(at.search_space(default))
    assert choices[0] == default
    assert len(choices) == len(set(choices)) == 9
    for lanes in (1, 4):
        for threads in (64, 128, 256):
            assert at.Schedule(4, 32, threads, lanes) in choices
    assert at.Schedule(4, 16, 128, 4) in choices
    assert all(s.vector_width == 1 for s in at.search_space(at.Schedule(4, 32, 128, 1)))


def test_horizontal_rules_isolate_vector_capabilities_in_one_plan():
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
