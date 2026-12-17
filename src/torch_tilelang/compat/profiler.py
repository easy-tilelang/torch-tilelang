"""Keep missing profiling evidence distinct from device execution failures."""

import logging
import math
from threading import Lock
from typing import NamedTuple

from ..errors import MeasurementUnavailableError

logger = logging.getLogger(__name__)
# MSPTI subscriptions and torch_npu profiling are process-wide resources.
_capture_lock = Lock()


def _round_order(count, index):
    """Rotate the starting runner each round, including when there are two."""
    return tuple((index + offset) % count for offset in range(count))


class _Kernel(NamedTuple):
    stream: tuple
    name: str
    start: int | float
    duration_ns: int | float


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
    if min(counts) <= 0 or len(kernels) != sum(counts) * repeats * batches:
        raise MeasurementUnavailableError("missing or extra NPU kernels")
    if len({e.stream for e in kernels}) != 1:
        raise MeasurementUnavailableError("ambiguous multi-stream NPU trace")
    kernels.sort(key=lambda e: e.start)
    samples = [[] for _ in counts]
    names = [None] * len(counts)
    cursor = 0
    for index in range(repeats):
        for version in _round_order(len(counts), index):
            count = counts[version]
            total = 0.0
            for _ in range(batches):
                group = kernels[cursor:cursor + count]
                cursor += count
                sequence = tuple(e.name for e in group)
                if names[version] is None:
                    names[version] = sequence
                elif sequence != names[version]:
                    raise MeasurementUnavailableError("inconsistent NPU kernel sequence")
                for event in group:
                    duration = event.duration_ns
                    if not math.isfinite(duration) or duration <= 0:
                        raise MeasurementUnavailableError("invalid NPU kernel duration")
                    total += duration
            samples[version].append(total / (1_000_000 * batches))
    return tuple(map(tuple, samples))


class _MonitorBusy(MeasurementUnavailableError):
    """Do not start a competing profiler while another subscriber owns capture."""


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


def measure_kernel_plans(runners, inputs, device, repeats, *, accept_short=None):
    """Collect comparable device times for all plans in one hardware capture."""
    import torch

    if device is None or device.type != "npu":
        raise MeasurementUnavailableError("NPU measurement unavailable")
    counts = tuple(runner.kernel_count for runner in runners)

    def run(batches):
        for index in range(repeats):
            for version in _round_order(len(counts), index):
                for _ in range(batches):
                    runners[version](*inputs)
        torch.npu.synchronize()

    with _capture_lock, torch.npu.device(device):
        for _ in range(10):
            for runner in runners:
                runner(*inputs)
        torch.npu.synchronize()
        try:
            if accept_short is not None:
                pilot = _measure_mspti(lambda: run(16), counts, repeats, 16)
                if accept_short(pilot):
                    return pilot
            return _measure_mspti(lambda: run(64), counts, repeats, 64)
        except _MonitorBusy:
            raise
        except MeasurementUnavailableError as error:
            logger.debug("Using NPU trace fallback: %s", error)
        return _measure_trace(lambda: run(64), counts, repeats, 64)
