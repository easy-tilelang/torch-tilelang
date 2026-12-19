"""Keep missing profiling evidence distinct from device execution failures."""

import logging
import math
from statistics import median
from threading import Lock
from typing import NamedTuple

from ..errors import MeasurementUnavailableError

logger = logging.getLogger(__name__)
WARMUP_CALLS = 10
CALLS_PER_ROUND = 64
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


class KernelTiming(NamedTuple):
    """Mean milliseconds per invocation in each round.

    kernel_samples_ms[position][round] corresponds to names[position].
    """

    names: tuple[str, ...]
    samples_ms: tuple[float, ...]
    kernel_samples_ms: tuple[tuple[float, ...], ...]

    def summary(self):
        """Keep all rounds alongside their median, in launch order."""
        def stats(samples):
            return dict(median_us=median(samples) * 1000, samples_ms=samples)

        kernels = [dict(name=name, **stats(samples))
                   for name, samples in zip(self.names, self.kernel_samples_ms, strict=True)]
        return dict(kernels=kernels, **stats(self.samples_ms))


def _trace_kernels(events):
    """Normalize Chrome trace microseconds to the same units as MSPTI."""
    hardware = {
        e["pid"] for e in events
        if e.get("name") == "process_name" and e.get("args", {}).get("name") == "Ascend Hardware"
    }
    return [
        _Kernel((e["pid"], e["tid"]), e["name"], float(e["ts"]), float(e["dur"]) * 1000)
        for e in events if e.get("pid") in hardware and e.get("ph") == "X"
        and e.get("args", {}).get("Task Type", "").startswith("KERNEL")
    ]


def _samples(kernels, plans, repeats, batches):
    """Compiled plans need totals only. Probed callables also report individual launches."""
    if isinstance(plans[0], int):
        counts, names = plans, [None] * len(plans)
        by_launch = None
    else:
        counts, names = tuple(map(len, plans)), list(plans)
        by_launch = [[[] for _ in plan] for plan in plans]
    if min(counts) <= 0 or len(kernels) != sum(counts) * repeats * batches:
        raise MeasurementUnavailableError("missing or extra NPU kernels")
    if len({e.stream for e in kernels}) != 1:
        raise MeasurementUnavailableError("ambiguous multi-stream NPU trace")
    kernels.sort(key=lambda e: e.start)
    samples = [[] for _ in counts]
    divisor = 1_000_000 * batches
    cursor = 0
    for index in range(repeats):
        for version in _round_order(len(counts), index):
            count = counts[version]
            start = cursor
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
            samples[version].append(total / divisor)
            if by_launch is not None:
                # Stride across invocations to keep repeated kernel names distinct.
                for offset, times in enumerate(by_launch[version]):
                    times.append(sum(k.duration_ns for k in kernels[start + offset:cursor:count]) / divisor)
    if by_launch is None:
        return tuple(map(tuple, samples))
    return tuple(
        KernelTiming(sequence, tuple(times), tuple(map(tuple, columns)))
        for sequence, times, columns in zip(names, samples, by_launch, strict=True)
    )


class _MonitorBusy(MeasurementUnavailableError):
    """Do not start a competing profiler while another subscriber owns capture."""


def _monitor():
    try:
        from mspti import KernelMonitor, MsptiResult
    except (ImportError, OSError) as error:
        raise MeasurementUnavailableError(f"MSPTI unavailable: {error}") from error
    return KernelMonitor(), MsptiResult


def _capture_mspti(run):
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
        return [
            _Kernel((r.device_id, r.stream_id), r.name, r.start, r.end - r.start)
            for r in records if r.type.startswith("KERNEL")
        ]
    except (AttributeError, TypeError, ValueError) as error:
        raise MeasurementUnavailableError(f"invalid MSPTI kernel records: {error}") from error


def _capture_trace(run):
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
            return _trace_kernels(events)
        except (OSError, KeyError, ValueError, TypeError) as error:
            raise MeasurementUnavailableError(f"invalid NPU trace: {error}") from error


def _measure_mspti(run, plans, repeats, batches):
    return _samples(_capture_mspti(run), plans, repeats, batches)


def _measure_trace(run, plans, repeats, batches):
    return _samples(_capture_trace(run), plans, repeats, batches)


def _with_fallback(mspti, trace):
    try:
        return mspti()
    except _MonitorBusy:
        raise
    except MeasurementUnavailableError as error:
        logger.debug("Using NPU trace fallback: %s", error)
    return trace()


def _probe(runner, inputs):
    """Discover a callable's launch sequence outside the timed rounds."""
    import torch

    def run():
        runner(*inputs)
        torch.npu.synchronize()

    def names(kernels):
        if not kernels or len({k.stream for k in kernels}) != 1:
            raise MeasurementUnavailableError("expected NPU kernels on one stream")
        return tuple(k.name for k in sorted(kernels, key=lambda k: k.start))

    return _with_fallback(lambda: names(_capture_mspti(run)), lambda: names(_capture_trace(run)))


def benchmark_kernel_calls(runners, inputs, device, repeats):
    """Measure ordinary callables, including eager Torch, with observed kernel names."""
    import torch

    if device is None or device.type != "npu":
        raise MeasurementUnavailableError("NPU measurement unavailable")
    # Finish lazy compilation before acquiring the process-wide profiler lock.
    with torch.npu.device(device):
        for runner in runners:
            runner(*inputs)
        torch.npu.synchronize()
        with _capture_lock:
            sequences = tuple(_probe(runner, inputs) for runner in runners)
    return _measure(runners, inputs, device, repeats, sequences)


def measure_kernel_plans(runners, inputs, device, repeats, *, accept_short=None):
    """Collect comparable device times for all plans in one hardware capture."""
    counts = tuple(runner.kernel_count for runner in runners)
    return _measure(runners, inputs, device, repeats, counts, accept_short)


def _measure(runners, inputs, device, repeats, plans, accept_short=None):
    import torch

    if device is None or device.type != "npu":
        raise MeasurementUnavailableError("NPU measurement unavailable")

    def run(batches):
        for index in range(repeats):
            for version in _round_order(len(plans), index):
                for _ in range(batches):
                    runners[version](*inputs)
        torch.npu.synchronize()

    def mspti():
        if accept_short is not None:
            pilot = _measure_mspti(lambda: run(16), plans, repeats, 16)
            if accept_short(pilot):
                return pilot
        return _measure_mspti(lambda: run(CALLS_PER_ROUND), plans, repeats, CALLS_PER_ROUND)

    with _capture_lock, torch.npu.device(device):
        for _ in range(WARMUP_CALLS):
            for runner in runners:
                runner(*inputs)
        torch.npu.synchronize()
        return _with_fallback(mspti, lambda: _measure_trace(lambda: run(CALLS_PER_ROUND), plans, repeats, CALLS_PER_ROUND))
