"""Keep missing profiling evidence distinct from device execution failures."""

import ctypes
import logging
import math
import os
from threading import Lock
from typing import NamedTuple

from ..errors import MeasurementUnavailableError

logger = logging.getLogger(__name__)
# MSPTI subscriptions and torch_npu profiling are process-wide resources.
_capture_lock = Lock()
# Split the existing 64 calls per selection round into interleaved batches.
_BATCHES_PER_ROUND = 8


class _MonitorBusy(MeasurementUnavailableError):
    """Do not start a competing profiler while another subscriber owns capture."""


class _NoNativeKernels(MeasurementUnavailableError):
    """The reference has no compute time to compare for this specialization."""

    retryable = False


def profiling_active() -> bool:
    """Check ownership without registering a callback or loading MSPTI."""
    import torch

    if torch.autograd._profiler_enabled():
        return True
    try:
        # KernelMonitor.start can succeed and replace an existing callback.
        # CANN exposes the read-only session query only through its C API.
        running = ctypes.CDLL("libmspti.so", mode=os.RTLD_NOLOAD).msptiIsTracingSessionRunning
    except (AttributeError, OSError):
        # No library loaded, or an older CANN with only start-time status.
        return False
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


def _samples(kernels, counts, repeats, batches):
    """Sum individual kernel durations, excluding all inter-launch gaps."""
    if any(count is not None and count <= 0 for count in counts):
        raise MeasurementUnavailableError("invalid compiled kernel count")
    # A Torch FX region has no static launch count. Each plan runs the same
    # number of times, so one unknown can be recovered from this capture.
    # Check every invocation's sequence below before trusting that split.
    if None in counts:
        total, remainder = divmod(len(kernels), repeats * batches)
        if counts.count(None) != 1 or remainder:
            raise MeasurementUnavailableError("ambiguous NPU kernel count")
        observed = total - sum(c for c in counts if c is not None)
        counts = tuple(observed if c is None else c for c in counts)
    if min(counts) < 0 or len(kernels) != sum(counts) * repeats * batches:
        raise MeasurementUnavailableError("missing or extra NPU kernels")
    if len({e.stream for e in kernels}) != 1:
        raise MeasurementUnavailableError("ambiguous multi-stream NPU trace")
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
                    raise MeasurementUnavailableError("inconsistent NPU kernel sequence")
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
        raise _NoNativeKernels("no native compute kernels to compare")
    samples = tuple(tuple(map(sum, zip(*plan))) for plan in launches)
    return KernelCapture(tuple(names), samples, tuple(tuple(map(tuple, plan)) for plan in launches))


def _monitor():
    try:
        from mspti import KernelMonitor, MsptiResult
    except (ImportError, OSError) as error:
        raise MeasurementUnavailableError(f"MSPTI unavailable: {error}") from error
    return KernelMonitor(), MsptiResult


def _measure_mspti(run, counts, repeats, batches):
    """Capture native activity records in memory without a trace export."""
    monitor, result = _monitor()
    records = []
    status = monitor.start(records.append)
    if status == result.MSPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED:
        raise _MonitorBusy("another profiler is active")
    if status != result.MSPTI_SUCCESS:
        raise MeasurementUnavailableError(f"MSPTI start failed: {status}")
    try:
        run()
    finally:
        # Stop also flushes the callback queue. Never retry a failing runner.
        status = monitor.stop()
    if status != result.MSPTI_SUCCESS:
        raise MeasurementUnavailableError(f"MSPTI stop failed: {status}")
    try:
        kernels = [
            _Kernel((r.device_id, r.stream_id), r.name, r.start, r.end - r.start)
            for r in records if r.type.startswith("KERNEL")
        ]
        return _samples(kernels, counts, repeats, batches)
    except (AttributeError, TypeError, ValueError) as error:
        raise MeasurementUnavailableError(f"invalid MSPTI kernel records: {error}") from error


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


def measure_kernel_plans(runners, inputs, device, repeats, **kwargs):
    return capture_kernel_plans(runners, inputs, device, repeats, **kwargs).samples


def _median_rounds(capture):
    """Reduce interleaved batches by whole-plan time, preserving launch contributions."""
    launches = []
    size = _BATCHES_PER_ROUND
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
        for _ in range(10):
            for runner in runners:
                runner(*inputs)
        torch.npu.synchronize()
        groups = 1 if raw else _BATCHES_PER_ROUND
        try:
            if accept_short is not None:
                pilot = collect(_measure_mspti, repeats, 16)
                if accept_short(pilot.samples):
                    return pilot
            capture = collect(_measure_mspti, repeats * groups, 64 // groups)
        except (_MonitorBusy, _NoNativeKernels):
            raise
        except MeasurementUnavailableError as error:
            logger.debug("Using NPU trace fallback: %s", error)
            capture = collect(_measure_trace, repeats * groups, 64 // groups)
        return capture if raw else _median_rounds(capture)
