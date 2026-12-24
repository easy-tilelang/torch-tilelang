"""Compiler and profiler adapters preserve the graph execution contract."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from torch_tilelang import GraphConfig, tuning_session
from torch_tilelang.compat import profiler
from torch_tilelang.compat import tilelang as graph_tilelang
from torch_tilelang.errors import MeasurementUnavailableError, UnsupportedGraphError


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


@pytest.mark.parametrize("profile", [False, True])
def test_preallocated_kernel_keeps_stream_setup_and_live_arguments(monkeypatch, profile):
    pytest.importorskip("tilelang.engine.host_mapped")
    from tilelang.engine.param import KernelParam
    from tilelang.jit.adapter import tvm_ffi
    from tilelang.jit.kernel import JITKernel
    from tvm import te

    from tests.unit._helpers import _require_native_ascend

    if not hasattr(tvm_ffi.TVMFFIKernelAdapter, "get_exportable_executable"):
        pytest.skip("TileLang does not expose the preallocated executable")
    config = GraphConfig(target="ascendc")
    _require_native_ascend(config)
    monkeypatch.setenv("TILELANG_ASCEND_PROFILE", str(int(profile)))
    source = te.placeholder((2,), name="source")
    result = te.compute((2,), lambda i: source[i] + source[i])
    func = te.create_prim_func([source, result])
    params = [KernelParam.from_buffer(func.buffer_map[p]) for p in func.params]
    context = graph_tilelang.resolve_graph_context(config)
    kernel = JITKernel(func, out_idx=[], backend_context=context, from_database=True)
    adapter = tvm_ffi.TVMFFIKernelAdapter(params, [], kernel.target, func)
    kernel._set_adapter(adapter)
    original = kernel.torch_function
    # Exercise the real adapter, replacing only the hardware boundaries.
    install = Mock()
    monkeypatch.setattr(tvm_ffi, "_install_torch_stream_exchange", install)
    adapter.executable = Mock()
    prepare = Mock(wraps=adapter._prepare_torch_device)
    monkeypatch.setattr(adapter, "_prepare_torch_device", prepare)
    bound = graph_tilelang._bind_graph_kernel(kernel)
    assert (bound is kernel) == profile
    assert kernel.torch_function is original
    a, b = (Mock(spec=torch.Tensor, device=SimpleNamespace(type="npu")) for _ in range(2))
    assert bound(a, b) == []
    assert bound(b, a) == []
    with pytest.raises(ValueError, match="expected 2 inputs"):
        bound(a)
    install.assert_called_once()
    assert prepare.call_count == (2 if profile else 1)
    assert adapter.executable.call_args_list == [call(a, b), call(b, a)]
    adapter.executable.side_effect = RuntimeError("launch failed")
    with pytest.raises(RuntimeError, match="launch failed"):
        bound(a, b)
    assert adapter.executable.call_count == 3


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
    capture = profiler._kernel_samples(events[::-1], (2, 1), 3, 2)
    base, fused = capture.samples
    assert capture.launch_samples[0] == ((0.005,) * 3, (0.003,) * 3)
    assert capture.launch_samples[1] == ((0.006,) * 3,)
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


def test_mspti_isolates_device_and_stream_before_inferring_native_launches(monkeypatch):
    records = [
        SimpleNamespace(name=e["name"], type="KERNEL_AIVEC", device_id=1, stream_id=3,
                        start=e["ts"], end=e["ts"] + e["dur"] * 1000)
        for e in _paired_trace()[1:]
    ]
    for device, stream in ((0, 3), (1, 7)):
        records.append(SimpleNamespace(name="unrelated", type="KERNEL_AIVEC", device_id=device, stream_id=stream, start=0, end=1))
    monkeypatch.setattr(profiler, "_monitor", lambda: (_Monitor(records), _Monitor))
    monkeypatch.setattr(profiler, "_current_mspti_stream", lambda: (1, 3))
    result = profiler._measure_mspti(lambda: None, (2, None), 3, 2)
    assert result.names == (("mm", "relu"), ("fused",))
    assert result.samples == ((0.008,) * 3, (0.006,) * 3)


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
    monkeypatch.setattr(torch, "npu", SimpleNamespace(device=lambda _: nullcontext(), synchronize=lambda: None), raising=False)

    def runner():
        pass

    runner.kernel_count = 1
    return (runner, runner), (), SimpleNamespace(type="npu"), 3


@pytest.fixture
def activity_api(monkeypatch):
    # Synthetic monitors must never switch activity on a real subscription.
    kinds = SimpleNamespace(MSPTI_ACTIVITY_KIND_KERNEL=SimpleNamespace(value=2))
    monkeypatch.setitem(sys.modules, "mspti", SimpleNamespace(MsptiActivityKind=kinds))
    api = SimpleNamespace(msptiActivityIsEnabled=Mock(return_value=False))
    monkeypatch.setattr(profiler, "_loaded_mspti", lambda: api)
    return api


@pytest.fixture
def tuning_capture(fake_capture, activity_api, monkeypatch):
    runners, _, device, _ = fake_capture
    runners[0].kernel_reports = (SimpleNamespace(name="op"),)
    caller = SimpleNamespace(device=device, stream_id=1)
    torch.npu.current_stream = lambda: caller
    torch.npu.Stream = lambda: SimpleNamespace(device=device, stream_id=3)
    torch.npu.stream = nullcontext
    monkeypatch.setattr(profiler, "_current_mspti_stream", lambda: (2, 3))
    monkeypatch.setattr(profiler, "_measure_trace", lambda *a: pytest.fail("unexpected trace export"))
    monitor = _Monitor()
    monkeypatch.setattr(profiler, "_monitor", lambda: (monitor, _Monitor))

    def deliver(name="op", stream=3, duration=1000):
        for i in reversed(range(2 * 3 * 4 * 8)):
            monitor.callback(SimpleNamespace(name=name, type="KERNEL_AIVEC", device_id=2, stream_id=stream,
                                             start=i * 5000, end=i * 5000 + duration))
        return monitor.MSPTI_SUCCESS

    return monitor, deliver


def test_tuning_scope_polls_each_window_and_releases_subscription(fake_capture, tuning_capture):
    monitor, deliver = tuning_capture
    flushes = 0

    def flush():
        nonlocal flushes
        flushes += 1
        if flushes % 2:
            return deliver("warmup", stream=1)
        return deliver(duration=flushes * 1000)

    monitor.flush_all = flush
    with tuning_session():
        assert not hasattr(monitor, "callback")
        for duration in (0.002, 0.004):
            with tuning_session():
                assert profiler.measure_kernel_plans(*fake_capture) == ((duration,) * 3,) * 2
            assert monitor.stopped == 0
        with ThreadPoolExecutor(max_workers=1) as pool:
            with pytest.raises(MeasurementUnavailableError, match="another profiler"):
                pool.submit(profiler.measure_kernel_plans, *fake_capture).result()
    assert flushes == 4 and monitor.stopped == 1


@pytest.mark.parametrize("status", [None, 0, -1], ids=["missing", "success", "failure"])
def test_legacy_flush_requests_delivery_once_per_window(fake_capture, tuning_capture, activity_api, monkeypatch, status):
    monitor, deliver = tuning_capture
    del activity_api.msptiActivityIsEnabled
    driver = SimpleNamespace()
    if status is not None:
        driver.halProfDataFlush = Mock(return_value=status)
    monkeypatch.setattr(profiler.ctypes, "CDLL", Mock(return_value=driver))
    with tuning_session():
        for _ in range(2):
            ready = iter((False, False, True))
            monitor.flush_all = lambda: deliver() if next(ready) else monitor.MSPTI_SUCCESS
            assert profiler.measure_kernel_plans(*fake_capture) == ((0.001,) * 3,) * 2
    if status is not None:
        assert [c.args[:2] for c in driver.halProfDataFlush.call_args_list] == [(2, 50), (2, 50)]
    assert monitor.stopped == 1


@pytest.mark.parametrize("failure", [None, "flush", "enable"])
def test_tuning_drains_pending_kernels_and_restores_activity(fake_capture, tuning_capture, activity_api, monkeypatch, failure):
    monitor, deliver = tuning_capture
    monkeypatch.setattr(profiler, "_flush_legacy_kernel_channel", lambda _: pytest.fail("unexpected driver flush"))
    activity_api.msptiActivityIsEnabled = Mock(side_effect=lambda kind: hasattr(monitor, "callback"))
    activity_api.msptiActivityDisable = Mock(return_value=0)
    activity_api.msptiActivityEnable = Mock(return_value=int(failure == "enable"))
    retry = Mock(side_effect=lambda run, counts, repeats, batches: _capture_times(((2.,) * repeats,) * 2))
    monkeypatch.setattr(profiler, "_measure_mspti", retry)
    with tuning_session():
        monitor.flush_all = deliver
        profiler.measure_kernel_plans(*fake_capture)
        activity_api.msptiActivityDisable.assert_not_called()

        def flush():
            if not activity_api.msptiActivityDisable.called:
                return monitor.MSPTI_SUCCESS
            activity_api.msptiActivityEnable.assert_not_called()
            return 1 if failure == "flush" else deliver()

        monitor.flush_all = flush
        samples = profiler.measure_kernel_plans(*fake_capture)
        activity_api.msptiActivityDisable.assert_called_once_with(2)
        activity_api.msptiActivityEnable.assert_called_once_with(2)
        assert retry.called == bool(failure)
        expected = 2. if failure else 0.001
        assert samples == ((expected,) * 3,) * 2
    assert monitor.stopped == 1


def test_slow_first_flush_still_polls_for_delayed_records(fake_capture, tuning_capture, monkeypatch):
    monitor, deliver = tuning_capture
    elapsed = 0.

    def flush():
        nonlocal elapsed
        if not elapsed:
            elapsed = 2 * profiler._FLUSH_TIMEOUT
            return monitor.MSPTI_SUCCESS
        return deliver()

    monitor.flush_all = flush
    monkeypatch.setattr(profiler, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=lambda _: None))
    monkeypatch.setattr(profiler, "_measure_mspti", lambda *args: pytest.fail("unexpected isolated retry"))
    with tuning_session():
        assert profiler.measure_kernel_plans(*fake_capture) == ((0.001,) * 3,) * 2
    assert monitor.stopped == 1


@pytest.mark.parametrize("failure", ["timeout", "status", "wrong_sequence"])
def test_tuning_discards_bad_window_before_isolated_retry(fake_capture, tuning_capture, monkeypatch, failure):
    monitor, deliver = tuning_capture
    monkeypatch.setattr(profiler, "_FLUSH_TIMEOUT", 0)
    monitor.flush_all = lambda: deliver("unrelated") if failure == "wrong_sequence" else int(failure == "status")

    def retry(run, counts, repeats, batches):
        assert monitor.stopped == 1
        return _capture_times(((1.,) * repeats, (2.,) * repeats))

    monkeypatch.setattr(profiler, "_measure_mspti", retry)
    with tuning_session():
        assert profiler.measure_kernel_plans(*fake_capture) == ((1.,) * 3, (2.,) * 3)
    assert monitor.stopped == 1


def test_native_measurement_closes_shared_monitor_before_inferring_count(fake_capture, tuning_capture, monkeypatch):
    monitor, deliver = tuning_capture
    monitor.flush_all = deliver

    def native():
        pass

    native.kernel_count = None

    def isolated(run, counts, repeats, batches):
        assert monitor.stopped == 1 and counts == (1, None)
        return _capture_times(((1.,) * repeats, (2.,) * repeats))

    with tuning_session():
        profiler.measure_kernel_plans(*fake_capture)
        assert monitor.stopped == 0
        monkeypatch.setattr(profiler, "_measure_mspti", isolated)
        runners, *args = fake_capture
        assert profiler.measure_kernel_plans((runners[0], native), *args) == ((1.,) * 3, (2.,) * 3)
    assert monitor.stopped == 1


def test_tuning_does_not_retry_synchronization_fault(fake_capture, tuning_capture):
    monitor, _ = tuning_capture
    monitor.flush_all = lambda: pytest.fail("unexpected flush")

    def synchronize():
        if hasattr(monitor, "callback"):
            raise RuntimeError("device fault")

    torch.npu.synchronize = synchronize
    with pytest.raises(RuntimeError, match="device fault"), tuning_session():
        profiler.measure_kernel_plans(*fake_capture)
    assert monitor.stopped == 1


@pytest.mark.parametrize("status", [0, 1, 2])
def test_mspti_missing_data_or_monitor_unavailable(fake_capture, monkeypatch, status):
    monitor = _Monitor(status=status)
    monkeypatch.setattr(profiler, "_monitor", lambda: (monitor, _Monitor))

    def fallback(run, counts, repeats, batches):
        return _capture_times(((1.,) * repeats, (2.,) * repeats))

    monkeypatch.setattr(profiler, "_measure_trace", fallback)
    if status == 2:
        with pytest.raises(MeasurementUnavailableError, match="another profiler"):
            profiler.measure_kernel_plans(*fake_capture)
    else:
        assert profiler.measure_kernel_plans(*fake_capture) == ((1.,) * 3, (2.,) * 3)
    assert monitor.stopped == (status == 0)


@pytest.mark.parametrize("stream", [None, (0, 3)], ids=["unknown", "incomplete"])
def test_unusable_multi_stream_capture_skips_export_and_retry(fake_capture, monkeypatch, stream):
    records = [SimpleNamespace(name="op", type="KERNEL_AIVEC", device_id=0, stream_id=i, start=0, end=1) for i in (3, 7)]
    monkeypatch.setattr(profiler, "_monitor", lambda: (_Monitor(records), _Monitor))
    monkeypatch.setattr(profiler, "_current_mspti_stream", lambda: stream)
    monkeypatch.setattr(profiler, "_measure_trace", lambda *a: pytest.fail("unexpected trace export"))
    with pytest.raises(MeasurementUnavailableError, match="multi-stream") as exc:
        profiler.capture_kernel_plans(*fake_capture)
    assert not exc.value.retryable


def _capture_times(samples):
    return profiler.KernelCapture((("a",), ("b",)), samples, tuple((s,) for s in samples))


@pytest.mark.parametrize("clear,expected", [(True, [(3, 16)]), (False, [(3, 16), (24, 8)])])
def test_short_capture_requires_clear_win(fake_capture, monkeypatch, clear, expected):
    calls = []

    def capture(run, counts, repeats, batches):
        calls.append((repeats, batches))
        run()
        return _capture_times(((float(batches),) * repeats,) * len(counts))

    monkeypatch.setattr(profiler, "_measure_mspti", capture)
    samples = profiler.measure_kernel_plans(*fake_capture, accept_short=lambda _: clear)
    assert samples == ((float(expected[-1][1]),) * 3,) * 2
    assert calls == expected


@pytest.mark.parametrize("trace", [False, True])
def test_regular_search_resists_spikes_with_four_batches(fake_capture, monkeypatch, trace):
    from torch_tilelang.fusion import _kernel_decision

    launches = []
    plans = (lambda: launches.append("base"), lambda: launches.append("trial"))
    for plan in plans:
        plan.kernel_count = 1

    def capture(run, counts, repeats, batches):
        run()
        # The device speeds up across rounds. A single slow batch in each
        # would make the faster plan lose all three arithmetic means.
        assert (repeats, batches) == (12, 8)
        base = tuple(t for t in (3., 2., 1.) for _ in range(4))
        trial = tuple(t * (8. if i % 4 == 0 else 0.75) for i, t in enumerate(base))
        return _capture_times((base, trial))

    if trace:
        def unavailable():
            raise MeasurementUnavailableError("missing optional package")

        monkeypatch.setattr(profiler, "_monitor", unavailable)
    monkeypatch.setattr(profiler, "_measure_trace" if trace else "_measure_mspti", capture)
    result = profiler.capture_kernel_plans(plans, *fake_capture[1:])
    batch = ["base"] * 8 + ["trial"] * 8
    assert launches == ["base", "trial"] * 10 + (batch + batch[::-1]) * 6
    assert result.samples == ((3., 2., 1.), (2.25, 1.5, 0.75))
    assert _kernel_decision(*result.samples).accepted


def test_round_median_uses_the_same_batches_for_all_launches():
    # The two launches trade places. Only their sum measures the plan.
    first = (1., 7., 1., 8., 1., 9., 1., 10.)
    second = (5., 1., 6., 1., 9., 2., 11., 3.)
    totals = tuple(a + b for a, b in zip(first, second))
    capture = profiler.KernelCapture((("x", "y"),), (totals,), ((first, second),))
    result = profiler._median_rounds(capture, 8)
    assert result.names == capture.names
    assert result.samples == ((9.5,),)
    assert result.launch_samples == (((4.5,), (5.,)),)


def test_active_profiler_prevents_warmup_and_capture(fake_capture, monkeypatch):
    def run():
        pytest.fail("cannot warm up or time kernels during external profiling")

    run.kernel_count = 1
    monkeypatch.setattr(torch.autograd, "_profiler_enabled", lambda: True)
    with pytest.raises(MeasurementUnavailableError, match="another profiler") as exc:
        profiler.capture_kernel_plans((run,), *fake_capture[1:])
    assert exc.value.retryable


def test_no_native_launches_require_complete_compiled_evidence(fake_capture, monkeypatch):
    # Rotate both compiled schedules and a reference with no compute launches.
    records = []
    for i in range(3):
        for version in profiler._round_order(3, i):
            if version != 2:
                for _ in range(16):
                    records.append(SimpleNamespace(name=f"k{version}", type="KERNEL_AIVEC", device_id=0, stream_id=3,
                                                   start=len(records), end=len(records) + 1))
    monitor = _Monitor(records)
    monkeypatch.setattr(profiler, "_monitor", lambda: (monitor, _Monitor))
    monkeypatch.setattr(profiler, "_measure_trace", lambda *a: pytest.fail("unexpected trace export"))

    def native():
        pass

    native.kernel_count = None
    plans, inputs, device, repeats = fake_capture
    with pytest.raises(MeasurementUnavailableError, match="no native compute kernels") as exc:
        profiler.capture_kernel_plans((*plans, native), inputs, device, repeats, accept_short=lambda _: True)
    assert not exc.value.retryable
    assert monitor.stopped == 1

    # The same total count with a damaged compiled sequence is inconclusive.
    records[-1].name = "unexpected"
    with pytest.raises(MeasurementUnavailableError, match="inconsistent") as exc:
        profiler._measure_mspti(lambda: None, (1, 1, None), repeats, 16)
    assert exc.value.retryable


@pytest.mark.parametrize("counts", [(2, None), (None, 1)])
def test_infer_one_plan_count_from_repeated_hardware_sequence(counts):
    capture = profiler._kernel_samples(_paired_trace(), counts, 3, 2)
    assert capture.names == (("mm", "relu"), ("fused",))
    assert capture.counts == (2, 1)
    assert capture.samples == ((0.008,) * 3, (0.006,) * 3)


def test_raw_capture_measures_native_and_compiled_launches_together(fake_capture, monkeypatch):
    _, _, device, repeats = fake_capture
    records = []

    def monitor():
        records.clear()
        return _Monitor(records), _Monitor

    def launch(name, duration_ns):
        start = len(records) * 100_000
        records.append(SimpleNamespace(name=name, type="KERNEL_AICORE", device_id=0, stream_id=3,
                                       start=start, end=start + duration_ns))

    def eager(x):
        launch("mm", x)
        launch("relu", 3000)

    def compiled(x):
        launch("fused", x + 1000)

    eager.kernel_count, compiled.kernel_count = None, 1
    monkeypatch.setattr(profiler, "_monitor", monitor)
    result = profiler.capture_kernel_plans((eager, compiled), (5000,), device, repeats, raw=True)
    assert len(records) == 3 * repeats * profiler.CALLS_PER_ROUND
    assert result.names == (("mm", "relu"), ("fused",))
    assert result.samples == ((0.008,) * repeats, (0.006,) * repeats)
    assert result.launch_samples == (((0.005,) * repeats, (0.003,) * repeats), ((0.006,) * repeats,))


@pytest.mark.parametrize("failure", ["ambiguous", "partial", "empty", "unnamed", "reordered", "stream"])
def test_unknown_launch_count_still_requires_a_complete_repeatable_trace(failure):
    events, counts = _paired_trace(), (None, 1)
    if failure == "ambiguous":
        counts = (None, None)
    elif failure == "partial":
        events.pop()
    elif failure == "empty":
        counts = (None, 3)
    elif failure == "unnamed":
        for event in events[1:]:
            event["name"] = ""
    elif failure == "reordered":
        events[1]["name"], events[2]["name"] = events[2]["name"], events[1]["name"]
    else:
        events[1]["tid"] = 3
    with pytest.raises(MeasurementUnavailableError):
        profiler._kernel_samples(events, counts, 3, 2)
