"""Ensure that only a complete hardware trace can change a selection."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from torch_tilelang import GraphConfig, UnsupportedGraphError, tuning_session
from torch_tilelang.compat import profiler
from torch_tilelang.compat.tilelang import named_primfunc, resolve_graph_context
from torch_tilelang.errors import MeasurementUnavailableError
from torch_tilelang import fx_to_relax


@pytest.mark.parametrize("target,backend", [("ascendc", "ascend"), ("ascend", "ascend"), ("pto", "pto")])
def test_resolves_installed_backend(target, backend):
    config = GraphConfig(target)
    context = resolve_graph_context(config)
    assert context.module.name == backend
    assert context.target.kind.name == "ascend"
    assert context.execution_backend.name
    if target == "ascendc":
        assert context.target.attrs["mcpu"] == "dav-3510"


def test_invalid_target():
    with pytest.raises(UnsupportedGraphError):
        resolve_graph_context(GraphConfig("cuda"))


def test_id_tracks_target_and_body():
    x = torch.ones(4)

    def req(f):
        return next(v for k, v in fx_to_relax(torch.fx.symbolic_trace(f), (x,)).functions.items() if k.name_hint != "main")

    def key(fn, target):
        return str(named_primfunc(fn, GraphConfig(target)).attrs["global_symbol"])[-8:]

    a, b = req(lambda x: x + 1), req(lambda x: x + 2)
    assert key(a, "pto") != key(a, "ascend") != key(b, "ascend")
    assert key(a, "ascend") == key(a.with_attr("global_symbol", "other"), "ascend")
    assert key(a, "ascendc") == key(a, '{"kind":"ascend","mcpu":"dav-3510"}')


def event(name, start, ns, stream=1):
    return SimpleNamespace(name=name, start=start, end=start + ns, type="KERNEL_AIVEC", device_id=0, stream_id=stream)


def test_external_torch_profiler_blocks_tuning(monkeypatch):
    monkeypatch.setattr(torch.npu, "device", nullcontext)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], acc_events=True):
        with pytest.raises(MeasurementUnavailableError, match="another profiler"):
            profiler.capture_kernel_plans((lambda: pytest.fail("unexpected warmup"),), (), None, 3)


@pytest.mark.parametrize("count", [1, 2, 3, 7])
@pytest.mark.parametrize("groups", [1, 4, 8])
def test_sums_launch_durations_without_gaps(count, groups):
    names = tuple(("same", str(i), "same") for i in range(count))
    events = []
    for n in range(3 * groups):
        for i in profiler._round_order(count, n):
            for _ in range(8):
                for name in names[i]:
                    events.append(event(name, 2**61 + len(events) * 1000000, 1000 * (i + 1)))
    trace = profiler._summarize(events, names, 3, groups, 8)
    for i in range(count):
        assert trace.samples[i] == pytest.approx([0.003 * (i + 1)] * 3)
        assert sum(trace.launches[i][0]) == pytest.approx(trace.samples[i][0])
    events[1].name = "changed"
    with pytest.raises(MeasurementUnavailableError):
        profiler._summarize(events, names, 3, groups, 8)


def test_spikes_do_not_contribute_to_median():
    records = [event("k", n * 2000000, ns) for n, ns in enumerate([1000, 2000, 4000, 1000000])]
    trace = profiler._summarize(records, [("k",)], 1, 4, 1)
    assert trace.samples == ((0.003,),)


@pytest.fixture
def monitor(monkeypatch):
    class Monitor:
        def __init__(self):
            self.events = []
            self.flushes = 0
            self.stopped = False

        def flush_all(self):
            self.flushes += 1
            if self.flushes >= 3:
                for record in self.events:
                    self.receive(record)
                self.events.clear()

        def stop(self):
            self.stopped = True

    monitor = Monitor()
    trace = profiler._Trace()
    trace.monitor = monitor
    monitor.receive = trace.receive
    monkeypatch.setattr(profiler, "_subscription", SimpleNamespace(release=lambda: None))
    current = SimpleNamespace(device=SimpleNamespace(index=0), npu_stream=1234)
    runtime = SimpleNamespace(get_logic_dev_id_by_user_dev_id=lambda i: (i, 0), stream_get_id=lambda handle: (1, 0))
    monkeypatch.setitem(sys.modules, "acl", SimpleNamespace(rt=runtime))
    monkeypatch.setattr(torch.npu, "current_stream", lambda: current)
    monkeypatch.setattr(torch.npu, "synchronize", lambda *_: None)
    return trace, monitor


def test_capture_filters_by_mapped_device_and_runtime_stream(monitor):
    trace, m = monitor
    runtime = sys.modules["acl"].rt
    runtime.get_logic_dev_id_by_user_dev_id = {0: (7, 0)}.__getitem__
    runtime.stream_get_id = {1234: (3, 0)}.__getitem__
    target = event("selected", 100, 25, stream=3)
    other = event("other_stream", 150, 25, stream=5)
    target.device_id = other.device_id = 7
    m.events.extend([event("other_device", 50, 10, stream=3), target, other])
    assert trace.window(lambda: None, None, 1) == [target]


def test_delivery_poll_and_reversed_records(monitor):
    trace, m = monitor

    def submit():
        m.events.extend([event("second", 300, 50), event("first", 100, 25), event("unrelated", 50, 10, 2)])

    assert [k.name for k in trace.window(submit, None, 2)] == ["first", "second"]
    assert m.flushes == 3
    assert trace.monitor is m and not m.stopped
    m.receive(event("late", 450, 30))
    assert len(trace.records) == 2
    m.events.append(event("between", 400, 50))
    assert [k.name for k in trace.window(lambda: m.events.append(event("next", 500, 50)), None, 1)] == ["next"]
    assert trace.monitor is m and not m.stopped
    trace.close()
    assert m.stopped


@pytest.mark.parametrize("invalid", [[], [event("wrong", 1, 1, 2)], [event("bad", 1, 0)], [event("bad", 1, -1)]])
def test_invalid_windows_never_succeed(monitor, invalid, monkeypatch):
    trace, m = monitor
    monkeypatch.setattr(profiler, "monotonic", iter([0, 1]).__next__)
    with pytest.raises(MeasurementUnavailableError):
        trace.window(lambda: m.events.extend(invalid), None, 1)
    assert m.stopped


def test_device_fault_is_not_retried(monitor):
    trace, m = monitor

    def fail():
        raise RuntimeError("device failure")

    with pytest.raises(RuntimeError, match="device failure"):
        trace.window(fail, None, 1)
    assert m.flushes == 1


def test_nested_sessions_are_lazy_and_released_on_error():
    with pytest.raises(ValueError):
        with tuning_session():
            trace = profiler._local.trace
            with tuning_session():
                assert trace is profiler._local.trace and trace.monitor is None
                raise ValueError()
    assert not hasattr(profiler._local, "trace")


def test_stop_delivers_buffered_window(monitor, monkeypatch):
    trace, m = monitor
    monkeypatch.setattr(profiler, "monotonic", iter([0, 1]).__next__)
    monkeypatch.setattr(m, "stop", lambda: trace.receive(m.events[0]))
    assert [k.name for k in trace.window(lambda: m.events.append(event("last", 100, 50)), None, 1)] == ["last"]
    assert trace.monitor is None


def test_selection_keeps_complete_calls_and_exposes_all_benchmark_observations():
    # Every batch has a slow call. Component-wise medians would also turn the
    # two disjoint bottlenecks in the normal calls into a fictitious fast plan.
    rows = [(1, 9), (8, 2), (1, 9), (8, 2), (5, 5), (5, 5), (9, 1), (1, 801)]
    records = [event("k", i * 1000000, t * 1000) for i, row in enumerate(rows * 4) for t in row]
    selected = profiler._summarize(records, [("k", "k")], 1, 4, 8)
    assert selected.samples[0] == pytest.approx([0.010])
    assert sum(selected.launches[0][0]) == pytest.approx(0.010)
    raw = profiler._summarize(records, [("k", "k")], 1, 1, 32, raw=True)
    assert raw.samples[0] == pytest.approx([0.109])
    assert raw.calls[0][0] == pytest.approx(([0.010] * 7 + [0.802]) * 4)
