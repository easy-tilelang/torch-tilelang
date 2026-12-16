"""Compiler and profiler adapters preserve the graph execution contract."""

from types import SimpleNamespace

import pytest
import torch

from torch_tilelang import GraphConfig
from torch_tilelang.compat import profiler
from torch_tilelang.compat import tilelang as graph_tilelang
from torch_tilelang.errors import MeasurementUnavailableError, UnsupportedGraphError


def test_typed_profile_unavailability_is_translated(monkeypatch):
    errors = pytest.importorskip("tilelang.profiler.errors")

    def unavailable(*args, **kwargs):
        raise errors.ProfileUnavailableError("no kernel samples")

    monkeypatch.setattr(profiler, "do_bench", unavailable)
    with pytest.raises(MeasurementUnavailableError, match="no kernel samples"):
        profiler.measure(lambda: None, (), torch.device("cpu"), "wall")


def test_profiler_keeps_the_original_execution_error(monkeypatch):
    failure = RuntimeError("device execution failed")

    def broken(*args, **kwargs):
        raise failure

    monkeypatch.setattr(profiler, "do_bench", broken)
    with pytest.raises(RuntimeError) as result:
        profiler.measure(lambda: None, (), torch.device("cpu"), "wall")
    assert result.value is failure


def test_msprof_without_typed_errors_is_unavailable(monkeypatch):
    monkeypatch.setattr(profiler, "ProfileUnavailableError", None)
    with pytest.raises(MeasurementUnavailableError, match="typed profile errors are unsupported"):
        profiler.measure(lambda: None, (), torch.device("cpu"), "msprof")


@pytest.mark.parametrize(
    "device_compile,source_only,expected_codegen",
    [
        (True, False, "target.build.tilelang_pto"),
        (False, False, "target.build.tilelang_pto_without_compile"),
        (True, True, "target.build.tilelang_pto_without_compile"),
    ],
)
def test_preflight_checks_the_codegen_used_by_tilelang(monkeypatch, device_compile, source_only, expected_codegen):
    import tilelang.backend

    # Preflight needs only the capability, regardless of the adapter's name.
    context = SimpleNamespace(
        module=SimpleNamespace(name="pto"), target=SimpleNamespace(kind=SimpleNamespace(name="ascend")),
        execution_backend=SimpleNamespace(enable_device_compile=device_compile),
    )
    seen = []

    def resolve(requested_target):
        seen.append(requested_target)
        return context

    monkeypatch.setattr(graph_tilelang.Target, "list_kinds", staticmethod(lambda: ["ascend"]))
    functions = {"tl.TargetIsAscend": object(), expected_codegen: object()}
    monkeypatch.setattr(graph_tilelang.tvm, "get_global_func", lambda name, **kwargs: functions.get(name))
    monkeypatch.setattr(tilelang.backend, "create_backend_context", resolve)
    config = GraphConfig(target="pto")
    assert graph_tilelang.resolve_graph_context(config, source_only=source_only) is context
    assert seen == ["pto"]
    del functions[expected_codegen]
    with pytest.raises(UnsupportedGraphError, match=expected_codegen):
        graph_tilelang.resolve_graph_context(config, source_only=source_only)


def _paired_trace():
    events = [{"name": "process_name", "pid": 1, "args": {"name": "Ascend Hardware"}}]
    for order in ("AB", "BA", "AB"):
        for variant in order:
            for _ in range(2):
                for name, duration in ([("mm", 5), ("relu", 3)] if variant == "A" else [("fused", 6)]):
                    events.append(dict(name=name, dur=duration, ts=len(events) * 1000, tid=2, pid=1, ph="X",
                                       args={"Task Type": "KERNEL_AICORE"}))
    return events


def test_kernel_time_uses_hardware_duration_not_stream_gaps():
    events = _paired_trace()
    events += [dict(events[1], pid=2), dict(events[1], args={"Task Type": "EVENT RECORD"})]
    base, fused = profiler._kernel_samples(events[::-1], (2, 1), 3, 2)
    assert base == pytest.approx([0.008] * 3)
    assert fused == pytest.approx([0.006] * 3)


@pytest.mark.parametrize("invalid", ["missing", "extra", "other_stream", "wrong_sequence", "nan"])
def test_kernel_time_requires_complete_trace(invalid):
    events = _paired_trace()
    if invalid == "missing":
        events.pop()
    elif invalid == "extra":
        events.append(events[1])
    elif invalid == "other_stream":
        events[-1]["tid"] = 3
    elif invalid == "wrong_sequence":
        events[-1]["name"] = "different"
    else:
        events[-1]["dur"] = float("nan")
    with pytest.raises(MeasurementUnavailableError):
        profiler._kernel_samples(events, (2, 1), 3, 2)


class _Monitor:
    MSPTI_SUCCESS = 0
    MSPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED = 2

    def __init__(self, records=(), status=0):
        self.records = records
        self.status = status
        self.stopped = 0

    def start(self, callback):
        self.callback = callback
        return self.status

    def stop(self):
        self.stopped += 1
        for record in self.records:
            self.callback(record)
        return self.MSPTI_SUCCESS


def test_mspti_matches_trace_with_large_ns_timestamps_and_reverse_flush(monkeypatch):
    events = _paired_trace()
    records = []
    for event in reversed(events[1:]):
        start = 1_800_000_000_000_000_000 + event["ts"] * 1000
        records.append(SimpleNamespace(name=event["name"], type="KERNEL_AIVEC", device_id=0, stream_id=3,
                                       start=start, end=start + event["dur"] * 1000))
    monitor = _Monitor(records)
    monkeypatch.setattr(profiler, "_monitor", lambda: (monitor, _Monitor))
    assert profiler._measure_mspti(lambda: None, (2, 1), 3, 2) == profiler._kernel_samples(events, (2, 1), 3, 2)
    assert monitor.stopped == 1


def test_mspti_flushes_on_runner_fault_and_does_not_hide_it(monkeypatch):
    monitor = _Monitor()
    monkeypatch.setattr(profiler, "_monitor", lambda: (monitor, _Monitor))
    failure = RuntimeError("kernel fault")

    def run():
        raise failure

    with pytest.raises(RuntimeError) as exc:
        profiler._measure_mspti(run, (1, 1), 3, 2)
    assert failure is exc.value
    assert monitor.stopped == 1


@pytest.fixture
def fake_capture(monkeypatch):
    from contextlib import nullcontext

    monkeypatch.setattr(torch, "npu", SimpleNamespace(device=lambda _: nullcontext(), synchronize=lambda: None), raising=False)
    monkeypatch.setenv("TORCH_TILELANG_KERNEL_TIMER", "auto")

    def runner():
        pass

    runner.kernel_count = 1
    return (runner, runner), (), torch.device("cpu"), 3


@pytest.mark.parametrize("status", [0, 1, 2])
def test_mspti_missing_data_or_monitor_unavailable(fake_capture, monkeypatch, status):
    monitor = _Monitor(status=status)
    monkeypatch.setattr(profiler, "_monitor", lambda: (monitor, _Monitor))
    monkeypatch.setattr(profiler, "_measure_trace", lambda *a: "fallback")
    if status == 2:
        with pytest.raises(MeasurementUnavailableError, match="another profiler"):
            profiler.measure_kernel_plans(*fake_capture)
    else:
        assert profiler.measure_kernel_plans(*fake_capture) == "fallback"
    assert monitor.stopped == (status == 0)


@pytest.mark.parametrize("clear,expected", [(True, [16]), (False, [16, 64])])
def test_short_capture_requires_clear_win(fake_capture, monkeypatch, clear, expected):
    calls = []

    def capture(run, counts, repeats, batches):
        calls.append(batches)
        run()
        return batches

    monkeypatch.setattr(profiler, "_measure_mspti", capture)
    assert profiler.measure_kernel_plans(*fake_capture, accept_short=lambda _: clear) == expected[-1]
    assert calls == expected


def test_explicit_timer_modes(fake_capture, monkeypatch):
    def unavailable():
        raise MeasurementUnavailableError("missing optional package")

    monkeypatch.setattr(profiler, "_monitor", unavailable)
    monkeypatch.setattr(profiler, "_measure_trace", lambda *a: "trace")
    monkeypatch.setenv("TORCH_TILELANG_KERNEL_TIMER", "mspti")
    with pytest.raises(MeasurementUnavailableError, match="missing optional"):
        profiler.measure_kernel_plans(*fake_capture)
    monkeypatch.setenv("TORCH_TILELANG_KERNEL_TIMER", "trace")
    assert profiler.measure_kernel_plans(*fake_capture) == "trace"
