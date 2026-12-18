"""Exercise benchmark capture on real partitions with CPU kernels and no timing thresholds."""

from contextlib import nullcontext
from functools import partial
import json
from types import SimpleNamespace

import pytest
import torch

from scripts import benchmark_grouped_launches as benchmark, kernel_replay, transformer_timing
from tests.unit.test_runtime import _cpu_backend
from torch_tilelang.config import _ScheduleConfig
from torch_tilelang import GraphConfig, autotune, build_runner, candidates
from torch_tilelang.compat import profiler
from torch_tilelang.errors import MeasurementUnavailableError
from torch_tilelang.fusion import MEASUREMENT_ROUNDS
from torch_tilelang.schedules.ascend import schedule_primfunc


@pytest.fixture
def cpu_bags(monkeypatch, tmp_path):
    class BagKernel:
        def __init__(self, func, config):
            self.prim_func = schedule_primfunc(func, config)

        def __call__(self, *args):
            width = len(args) // 4
            for i, output in enumerate(args[-width:]):
                indices, offsets, table = args[3 * i:3 * i + 3]
                output.copy_(torch.nn.functional.embedding_bag(indices, table, offsets, mode="sum"))

    def backend(config):
        return _cpu_backend(monkeypatch, config=config, compiler=BagKernel)

    # Exercise the real search and decision path with CPU kernels and controlled device timings.
    monkeypatch.setenv("TORCH_TILELANG_AUTOTUNE_CACHE", str(tmp_path / "schedules.db"))
    monkeypatch.setattr(candidates, "compute_device", lambda _: SimpleNamespace(type="npu"))
    monkeypatch.setattr(candidates, "build_runner", partial(build_runner, kernel_compiler=BagKernel))
    monkeypatch.setattr(benchmark, "make_backend", backend)
    monkeypatch.setattr(kernel_replay, "JITKernel", BagKernel)
    monkeypatch.setattr(torch, "manual_seed", torch.default_generator.manual_seed)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_available=lambda: False, synchronize=lambda: None,
                                                     get_device_properties=lambda _: SimpleNamespace(vector_core_num=32),
                                                     device=lambda _: nullcontext()), raising=False)


def test_unequal_scheduled_grids_stop_before_timing(cpu_bags):
    with pytest.raises(ValueError, match="Unequal core allocations"):
        benchmark.run(torch.device("cpu"), "ascendc", bags=257, shared=False, rounds=3)


@pytest.mark.parametrize("shared,bags,cores", [(False, 128, 4), (True, 256, 8)])
def test_fixed_launches_replay_every_output_and_keep_live_graph_guards(cpu_bags, shared, bags, cores):
    inputs = benchmark.make_inputs("cpu", bags, shared)
    assert (inputs[0] is inputs[3]) == (inputs[2] is inputs[5]) == shared
    config = _ScheduleConfig(target="ascendc", vector_width=4)
    groups = {}
    for name, width in benchmark._WIDTHS.items():
        call, reports, _ = benchmark.prepare(inputs, config, width)
        part = benchmark.partition(reports)
        groups[name], outputs = benchmark.capture_group(call, part, width)
        replay = kernel_replay.preallocated(groups[name])
        assert replay.kernel_count == part.kernel_count == 4 // width
        with pytest.raises(RuntimeError, match="Expected grouped launches"):
            benchmark.capture_group(call, part, 4 if width == 2 else 2)
        for table in inputs[1::3]:
            table.add_(1)
        inputs[0].fill_(3)
        expected = benchmark.sums(*inputs)
        replay()
        torch.testing.assert_close(outputs, expected, check_stride=True)
        torch.testing.assert_close(call(), expected, check_stride=True)
        inputs[0][0] = -1
        with pytest.raises(RuntimeError, match="embedding_bag index"):
            call()
        inputs[0][0] = 3
    assert benchmark.cores_per_table(groups) == cores


@pytest.mark.parametrize("outcome,profile_wall,ratio", [
    ("accepted", [1] * 5, 2),
    ("accepted", [1, 1, 2, 1, 1], None),
    ("rejected", [2] * 5, 1),
    ("unavailable", [1] * 5, None),
    ("initial_only", [1] * 5, None),
    ("not_run", [1] * 5, None),
])
def test_grouped_report_distinguishes_selection_and_wall_timings(cpu_bags, monkeypatch, outcome, profile_wall, ratio):
    def select(runners, inputs, device, repeats):
        assert repeats == MEASUREMENT_ROUNDS and len(runners) > 1
        if outcome == "initial_only":
            assert [runner.kernel_count for runner in runners[:2]] == [4, 4]
            assert any(runner.kernel_count < 4 for runner in runners[2:])
        if outcome in ("unavailable", "initial_only"):
            raise MeasurementUnavailableError("incomplete trace")
        trial_ms = 1 if outcome == "accepted" else 3
        return [((2 if runner.kernel_count == 4 else trial_ms),) * repeats for runner in runners]

    def measure_initial(runners, inputs, device, repeats):
        assert [runner.kernel_count for runner in runners] == [4, 4]
        return [(2,) * repeats, (1,) * repeats]

    def capture(run, counts, repeats, batches):
        assert counts == (2, 1) and batches == 64
        # One 65 us outlier among 63 one-microsecond samples gives 2 us per kernel.
        events = []
        for i in range(repeats):
            for plan in profiler._round_order(len(counts), i):
                for j in range(batches):
                    duration = 65000 if j == 0 else 1000
                    events.extend([profiler._Kernel((0, 0), str(plan), len(events), duration)] * counts[plan])
        return profiler._samples(events, counts, repeats, batches)

    def paired(cases, device, repeats):
        samples = iter(profile_wall)

        def timer(fn, device, method):
            if method == "event":
                return 0.5
            if fn is cases["selection"]["optimized"]:
                return next(samples)
            return 2 if fn in (cases["end_to_end"]["split"], cases["selection"]["baseline"]) else 1

        return transformer_timing.benchmark_callables(cases, device, repeats, timer=timer)

    if outcome == "not_run":
        monkeypatch.setattr(candidates, "vector_core_budget", lambda *_: 1)
    if outcome == "initial_only":
        # Defer the initial candidate to the grouped trace, then resolve it separately on failure.
        monkeypatch.setattr("torch_tilelang.backend.compute_device", candidates.compute_device)
        monkeypatch.setattr("torch_tilelang.backend.autocast_dtype", lambda _: None)
        monkeypatch.setattr(profiler, "measure_kernel_plans", measure_initial)
    monkeypatch.setattr(autotune, "measure_kernel_plans", select)
    measure = benchmark.measure_kernel_plans

    def replay(runners, args, device, repeats, *, raw):
        assert raw
        return measure(runners, args, SimpleNamespace(type="npu"), repeats, raw=raw)

    monkeypatch.setattr(benchmark, "measure_kernel_plans", replay)
    monkeypatch.setattr(profiler, "_measure_mspti", capture)
    monkeypatch.setattr(benchmark, "benchmark_callables", paired)
    report = benchmark.run(torch.device("cpu"), "ascendc", bags=7, shared=False, rounds=5)
    report = json.loads(json.dumps(report, allow_nan=False))
    assert report["plans"]["baseline"]["partition"]["fusion_decision"] is None
    profile = report["plans"]["optimized"]["partition"]
    decision = profile["fusion_decision"]
    assert decision["accepted"] == (outcome in ("accepted", "initial_only"))
    if outcome == "initial_only":
        assert decision["baseline_device_ms"] == [2] * MEASUREMENT_ROUNDS
        assert decision["candidate_device_ms"] == [1] * MEASUREMENT_ROUNDS
    assert profile["kernel_count"] == (1 if outcome == "accepted" else 4)
    if outcome == "not_run":
        assert report["selection_measurement"] == {"status": "not_run"}
    elif outcome in ("unavailable", "initial_only"):
        assert report["selection_measurement"] == {"status": "unavailable", "reason": "incomplete trace"}
    else:
        assert report["selection_measurement"] == {"status": "measured", "rounds": MEASUREMENT_ROUNDS}
    protocol = report["protocol"]
    assert protocol["preparation_order"] == ["split", "merged", "baseline", "optimized"]
    assert protocol["rounds"] == 5 and protocol["selection_rounds"] == MEASUREMENT_ROUNDS
    assert protocol["round_statistic"] == {"kernel_ms": "mean", "event_ms": "median", "wall_ms": "median"}
    assert protocol["kernel_samples_per_round"] == 64 and protocol["across_rounds"] == "median"
    raw = report["timing"]["preallocated"]
    assert raw["split"]["kernel_ms"] == [0.004] * 5
    assert raw["merged"]["median_kernel_ms"] == 0.002
    assert report["timing"]["selection"]["baseline"]["wall_ms"] == [2] * 5
    assert report["timing"]["selection"]["optimized"]["wall_ms"] == profile_wall
    assert report["wall_speedup"] == {"split_over_merged": 2, "baseline_over_optimized": ratio}


def test_failed_search_after_slow_cache_hit_replaces_initial_measurement(cpu_bags, monkeypatch):
    attempts = []

    def measure(runners, inputs, device, repeats, *, accept_short=None):
        attempts.append(accept_short is not None)
        if accept_short is None:
            raise MeasurementUnavailableError("search failed")
        return [(1,) * repeats] + [(2,) * repeats] * (len(runners) - 1)

    monkeypatch.setattr(autotune.schedule_cache, "lookup", lambda *_: (4, 32, 128, 4))
    monkeypatch.setattr(autotune, "measure_kernel_plans", measure)
    inputs = benchmark.make_inputs("cpu", 7, shared=False)
    _, measurement = benchmark.prepare_optimized(inputs, GraphConfig(target="ascendc"))
    assert attempts == [True, False]
    assert measurement == {"status": "unavailable", "reason": "search failed"}
