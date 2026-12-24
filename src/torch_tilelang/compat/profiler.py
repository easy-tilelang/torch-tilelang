"""Keep missing profiling evidence distinct from device execution failures."""

import ctypes
from contextlib import contextmanager
from functools import partial
import logging
import math
import os
from threading import Lock, local
import time
from typing import NamedTuple

from ..compile_stats import phase
from ..errors import MeasurementUnavailableError

logger = logging.getLogger(__name__)
WARMUP_CALLS = 10
CALLS_PER_ROUND = 64
# MSPTI subscriptions and torch_npu profiling are process-wide resources.
_capture_lock = Lock()
_tuning = local()
_subscriber = None
_FLUSH_TIMEOUT = 0.100
# ascend_hal_base.h, also named PROF_CHANNEL_STARS_SOC_LOG by MSPTI.
_CHANNEL_STARS_SOC_LOG_BUFFER = 50


class _MonitorBusy(MeasurementUnavailableError):
    """Do not start a competing profiler while another subscriber owns capture."""


class _AmbiguousLaunches(MeasurementUnavailableError):
    """Other threads may have submitted work on the same stream."""


class _UnscorableTrace(MeasurementUnavailableError):
    """A second profiler or a new plan cannot resolve this comparison."""

    retryable = False


def _loaded_mspti():
    try:
        return ctypes.CDLL("libmspti.so", mode=os.RTLD_NOLOAD)
    except (AttributeError, OSError):
        return None


def _active_kernel_kind(lib):
    enabled = getattr(lib, "msptiActivityIsEnabled", None)
    if enabled is None:
        return None
    try:
        from mspti import MsptiActivityKind

        kind = MsptiActivityKind.MSPTI_ACTIVITY_KIND_KERNEL.value
    except (ImportError, OSError, AttributeError):
        return None
    enabled.restype = ctypes.c_bool
    return kind if enabled(kind) else None


def profiling_active() -> bool:
    """Check for competing profilers without registering a callback or loading MSPTI."""
    import torch

    if torch.autograd._profiler_enabled():
        return True
    owner = _subscriber
    if owner is not None:
        return owner is not getattr(_tuning, "session", None)
    # KernelMonitor.start can succeed and replace an existing callback.
    # Some releases expose a per-activity query before the session query.
    lib = _loaded_mspti()
    running = getattr(lib, "msptiIsTracingSessionRunning", None)
    if running is None:
        return _active_kernel_kind(lib) is not None
    active = ctypes.c_uint8()
    return running(ctypes.byref(active)) == 0 and bool(active.value)


def _round_order(count, index):
    """Rotate the starting runner each round, including when there are two."""
    return tuple((index + offset) % count for offset in range(count))


class _Kernel(NamedTuple):
    stream: tuple
    name: str
    start: int | float
    duration_ns: int | float


class KernelCapture(NamedTuple):
    """One verified launch sequence per plan, including repeated symbols."""

    names: tuple[tuple[str, ...], ...]
    samples: tuple[tuple[float, ...], ...]
    # Plan, launch position, round. Names alone cannot distinguish repeats.
    launch_samples: tuple[tuple[tuple[float, ...], ...], ...] = ()

    @property
    def counts(self) -> tuple[int, ...]:
        return tuple(map(len, self.names))


def _kernel_samples(events, counts, repeats, batches):
    """Normalize Chrome trace microseconds to the same units as MSPTI."""
    hardware = {
        e["pid"] for e in events
        if e.get("name") == "process_name" and e.get("args", {}).get("name") == "Ascend Hardware"
    }
    kernels = [
        _Kernel((e["pid"], e["tid"]), e["name"], float(e["ts"]), float(e["dur"]) * 1000)
        for e in events if e.get("pid") in hardware and e.get("ph") == "X"
        and e.get("args", {}).get("Task Type", "").startswith("KERNEL")
    ]
    return _samples(kernels, counts, repeats, batches)


def _current_mspti_stream():
    """Map Torch's user device and stream handle to the IDs in MSPTI records."""
    import torch

    try:
        import acl

        stream = torch.npu.current_stream()
        # Torch's stream_id identifies a pool entry, not the hardware stream.
        stream_id, status = acl.rt.stream_get_id(stream.npu_stream)
        if status:
            return None
        device_id, status = acl.rt.get_logic_dev_id_by_user_dev_id(stream.device.index)
    except (ImportError, OSError, AttributeError, TypeError, ValueError):
        return None
    return None if status else (device_id, stream_id)


def _samples(kernels, counts, repeats, batches, *, current_stream=None):
    # MSPTI captures process-wide activity. Isolate the submitting stream
    # before inferring Torch's launch count. Chrome trace IDs are not ACL IDs.
    streams = {event.stream for event in kernels}
    if len(streams) <= 1:
        return _stream_samples(kernels, counts, repeats, batches)
    stream = current_stream() if current_stream is not None else None
    if stream not in streams:
        raise _UnscorableTrace("ambiguous multi-stream NPU trace")
    try:
        return _stream_samples([e for e in kernels if e.stream == stream], counts, repeats, batches)
    except MeasurementUnavailableError as error:
        raise _UnscorableTrace(f"unusable multi-stream NPU trace: {error}") from error


def _stream_samples(kernels, counts, repeats, batches):
    """Sum individual kernel durations, excluding all inter-launch gaps."""
    if any(count is not None and count <= 0 for count in counts):
        raise MeasurementUnavailableError("invalid compiled kernel count")
    # A Torch FX region has no static launch count. Each plan runs the same
    # number of times, so one unknown can be recovered from this capture.
    # Check every invocation's sequence below before trusting that split.
    if None in counts:
        total, remainder = divmod(len(kernels), repeats * batches)
        if counts.count(None) != 1 or remainder:
            raise _AmbiguousLaunches("ambiguous NPU kernel count")
        observed = total - sum(c for c in counts if c is not None)
        counts = tuple(observed if c is None else c for c in counts)
    expected = sum(counts) * repeats * batches
    if min(counts) < 0 or len(kernels) < expected:
        raise MeasurementUnavailableError("missing NPU kernels")
    if len(kernels) > expected:
        raise _AmbiguousLaunches("extra NPU kernels")
    kernels.sort(key=lambda e: e.start)
    launches = [[[] for _ in range(count)] for count in counts]
    names = [None] * len(counts)
    cursor = 0
    for index in range(repeats):
        for version in _round_order(len(counts), index):
            count = counts[version]
            if not count:
                continue
            totals = [0.] * count
            for _ in range(batches):
                group = kernels[cursor:cursor + count]
                cursor += count
                sequence = tuple(e.name for e in group)
                if names[version] is None:
                    if any(not isinstance(name, str) or not name for name in sequence):
                        raise MeasurementUnavailableError("missing NPU kernel name")
                    names[version] = sequence
                elif sequence != names[version]:
                    raise _AmbiguousLaunches("inconsistent NPU kernel sequence")
                for position, event in enumerate(group):
                    duration = event.duration_ns
                    if not math.isfinite(duration) or duration <= 0:
                        raise MeasurementUnavailableError("invalid NPU kernel duration")
                    totals[position] += duration
            for series, total in zip(launches[version], totals):
                series.append(total / (1_000_000 * batches))
    # Only a complete, repeatable compiled trace distinguishes a reference
    # without compute launches from a broken capture. Never score it as free.
    if 0 in counts:
        raise _UnscorableTrace("no native compute kernels to compare")
    samples = tuple(tuple(map(sum, zip(*plan))) for plan in launches)
    return KernelCapture(tuple(names), samples, tuple(tuple(map(tuple, plan)) for plan in launches))


def _monitor():
    try:
        from mspti import KernelMonitor, MsptiResult
    except (ImportError, OSError) as error:
        raise MeasurementUnavailableError(f"MSPTI unavailable: {error}") from error
    return KernelMonitor(), MsptiResult


def _start_monitor(monitor, result, callback):
    status = monitor.start(callback)
    if status == result.MSPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED:
        raise _MonitorBusy("another profiler is active")
    if status != result.MSPTI_SUCCESS:
        raise MeasurementUnavailableError(f"MSPTI start failed: {status}")


def _measure_mspti(run, counts, repeats, batches):
    """Capture native activity records in memory without a trace export."""
    monitor, result = _monitor()
    records = []
    _start_monitor(monitor, result, records.append)
    try:
        run()
    finally:
        # Stop also flushes the callback queue. Never retry a failing runner.
        status = monitor.stop()
    if status != result.MSPTI_SUCCESS:
        raise MeasurementUnavailableError(f"MSPTI stop failed: {status}")
    return _mspti_samples(records, counts, repeats, batches)


def _mspti_samples(records, counts, repeats, batches):
    try:
        kernels = [
            _Kernel((r.device_id, r.stream_id), r.name, r.start, r.end - r.start)
            for r in records if r.type.startswith("KERNEL")
        ]
        return _samples(kernels, counts, repeats, batches, current_stream=_current_mspti_stream)
    except (AttributeError, TypeError, ValueError) as error:
        raise MeasurementUnavailableError(f"invalid MSPTI kernel records: {error}") from error


def _flush_legacy_kernel_channel(device_id):
    """Request device delivery on older MSPTI without an activity state query."""
    try:
        flush = ctypes.CDLL("libascend_hal.so", mode=os.RTLD_NOLOAD).halProfDataFlush
    except (AttributeError, OSError):
        return
    flush.argtypes = (ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint))
    flush.restype = ctypes.c_int
    # The byte count can already be zero while callbacks are still pending.
    size = ctypes.c_uint()
    status = flush(device_id, _CHANNEL_STARS_SOC_LOG_BUFFER, ctypes.byref(size))
    if status:
        logger.debug("Kernel channel flush unavailable on device %s (status %s), polling MSPTI", device_id, status)


def _drain_kernel_activity(device_id, flush):
    """Drain a synchronized window while keeping the subscription and callback installed."""
    lib = _loaded_mspti()
    if lib is None:
        return
    if not hasattr(lib, "msptiActivityIsEnabled"):
        # In these releases disabling activity stops parsing without draining it.
        _flush_legacy_kernel_channel(device_id)
        return
    kind = _active_kernel_kind(lib)
    disable = getattr(lib, "msptiActivityDisable", None)
    enable = getattr(lib, "msptiActivityEnable", None)
    if kind is None or disable is None or enable is None:
        return
    # Only the owning session calls this under _capture_lock. Ending kernel
    # activity lets MSPTI drain both device and parser buffers before delivery.
    status = disable(kind)
    if status:
        raise MeasurementUnavailableError(f"MSPTI kernel activity disable failed: {status}")
    try:
        flush()
    finally:
        status = enable(kind)
        if status:
            raise MeasurementUnavailableError(f"MSPTI kernel activity enable failed: {status}")


class _TuningSession:
    """Reserve one stream for measured launches. Warmups and user work stay on the caller stream."""

    def __init__(self):
        self.monitor = None
        self.stream = None
        self.records = None

    def close(self):
        global _subscriber
        if self.monitor is None:
            return
        try:
            status = self.monitor.stop()
            if status != self.success:
                raise _MonitorBusy(f"MSPTI stop failed: {status}")
        finally:
            self.monitor = _subscriber = None

    def _start(self):
        global _subscriber
        stream = _current_mspti_stream()
        if stream is None:
            return False
        monitor, result = _monitor()
        if not hasattr(monitor, "flush_all"):
            return False

        def receive(record):
            records = self.records
            if records is not None and (record.device_id, record.stream_id) == stream and record.type.startswith("KERNEL"):
                records.append(record)

        _start_monitor(monitor, result, receive)
        self.success = result.MSPTI_SUCCESS
        self.device_id = stream[0]
        self.monitor = monitor
        _subscriber = self
        return True

    def _flush(self, names, counts, repeats, batches):
        def flush():
            status = self.monitor.flush_all()
            if status != self.success:
                raise MeasurementUnavailableError(f"MSPTI flush failed: {status}")

        # A large initial flush can spend the entire timeout delivering callbacks.
        # Give the asynchronous tail its own bounded polling interval.
        expected = sum(counts) * repeats * batches
        flush()
        if len(self.records) < expected:
            # flush_all alone only delivers records already parsed on the host.
            _drain_kernel_activity(self.device_id, flush)
        deadline = time.monotonic() + _FLUSH_TIMEOUT
        while len(self.records) < expected:
            if time.monotonic() >= deadline:
                raise MeasurementUnavailableError(f"MSPTI flush timeout: {len(self.records)}/{expected} kernels")
            time.sleep(0.001)
            flush()
        capture = _mspti_samples(self.records, counts, repeats, batches)
        if capture.names != names:
            raise MeasurementUnavailableError("MSPTI launch sequence differs from compiled plans")
        return capture

    def _window(self, names, run, counts, repeats, batches):
        import torch

        current = torch.npu.current_stream()
        if self.stream is None or self.stream.device != current.device or self.stream == current:
            self.close()
            self.stream = torch.npu.Stream()
        if self.stream == current:
            return None
        with torch.npu.stream(self.stream):
            if self.monitor is None and not self._start():
                return None
            self.records = []
            try:
                run()
                try:
                    return self._flush(names, counts, repeats, batches)
                except MeasurementUnavailableError as error:
                    logger.debug("Retrying with an isolated MSPTI capture: %s", error)
                    return None
            finally:
                self.records = None

    def measure(self, runners, run, counts, repeats, batches):
        names = tuple(tuple(k.name for k in getattr(r, "kernel_reports", ())) for r in runners)
        if tuple(map(len, names)) == counts and all(counts):
            capture = self._window(names, run, counts, repeats, batches)
            if capture is not None:
                return capture
        # Unknown launch counts (e.g. native Torch) require a stop to delimit
        # the capture. Discard incomplete windows before retrying them as well.
        self.close()
        return _measure_mspti(run, counts, repeats, batches)


@contextmanager
def tuning_session():
    """Share a lazy MSPTI subscription across compiled calls on the current thread."""
    if getattr(_tuning, "session", None) is not None:
        yield
        return
    session = _tuning.session = _TuningSession()
    try:
        yield
    finally:
        del _tuning.session
        if session.monitor is not None:
            with _capture_lock:
                try:
                    session.close()
                except _MonitorBusy as error:
                    # The validated windows are complete. Preserve any runner exception.
                    logger.warning("%s", error)


def _measure_trace(run, counts, repeats, batches):
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from torch_npu.profiler import ProfilerActivity, profile, tensorboard_trace_handler

    with TemporaryDirectory() as tmp:
        trace = Path(tmp) / "kernels.json"
        with profile(
            activities=[ProfilerActivity.NPU],
            on_trace_ready=tensorboard_trace_handler(tmp, analyse_flag=False),
        ) as prof:
            run()
        prof.export_chrome_trace(str(trace))
        try:
            data = json.loads(trace.read_bytes())
            events = data if isinstance(data, list) else data["traceEvents"]
            return _kernel_samples(events, counts, repeats, batches)
        except (OSError, KeyError, ValueError, TypeError) as error:
            raise MeasurementUnavailableError(f"invalid NPU trace: {error}") from error


@phase("measurement")
def measure_kernel_plans(runners, inputs, device, repeats, **kwargs):
    return capture_kernel_plans(runners, inputs, device, repeats, **kwargs).samples


def _median_rounds(capture, size):
    """Reduce interleaved batches by whole-plan time, preserving launch contributions."""
    launches = []
    for totals, plan in zip(capture.samples, capture.launch_samples, strict=True):
        # Use the same two middle batches for every launch of a plan. Taking
        # independent per-kernel medians could invent an unrealistically fast plan.
        middle = []
        for start in range(0, len(totals), size):
            order = sorted(range(start, start + size), key=totals.__getitem__)
            middle.append((order[size // 2 - 1], order[size // 2]))
        launches.append(tuple(tuple((times[a] + times[b]) / 2 for a, b in middle) for times in plan))
    samples = tuple(tuple(map(sum, zip(*plan))) for plan in launches)
    return KernelCapture(capture.names, samples, tuple(launches))


def capture_kernel_plans(runners, inputs, device, repeats, *, accept_short=None, raw=False) -> KernelCapture:
    """Collect comparable device times for all plans in one hardware capture."""
    import torch

    if device is None or device.type != "npu":
        raise MeasurementUnavailableError("NPU measurement unavailable")
    counts = tuple(runner.kernel_count for runner in runners)

    def collect(measure, rounds, batch_size):
        return measure(lambda: run(rounds, batch_size), counts, rounds, batch_size)

    def run(rounds, batches):
        for index in range(rounds):
            for version in _round_order(len(counts), index):
                for _ in range(batches):
                    runners[version](*inputs)
        torch.npu.synchronize()

    with _capture_lock, torch.npu.device(device):
        if profiling_active():
            raise _MonitorBusy("another profiler is active")
        for _ in range(WARMUP_CALLS):
            for runner in runners:
                runner(*inputs)
        torch.npu.synchronize()
        # Regular search uses four interleaved batches. A pilot without
        # a clear winner warrants twice as many batches for confirmation.
        groups = 4 if accept_short is None else 8
        batch_size = 8
        if raw:
            groups, batch_size = 1, CALLS_PER_ROUND
        session = getattr(_tuning, "session", None)
        measure = partial(session.measure, runners) if session is not None else _measure_mspti
        try:
            if accept_short is not None:
                pilot = collect(measure, repeats, 16)
                if accept_short(pilot.samples):
                    return pilot
            capture = collect(measure, repeats * groups, batch_size)
        except (_MonitorBusy, _UnscorableTrace):
            raise
        except _AmbiguousLaunches:
            # Shared streams cannot disambiguate submissions by thread. The
            # previous capture synchronized the device, so inputs are ready.
            with torch.npu.stream(torch.npu.Stream()):
                capture = collect(_measure_mspti, repeats * groups, batch_size)
        except MeasurementUnavailableError as error:
            logger.debug("Using NPU trace fallback: %s", error)
            capture = collect(_measure_trace, repeats * groups, batch_size)
        return capture if raw else _median_rounds(capture, groups)
