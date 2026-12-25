"""MSPTI timing. Each sample is a sum over launches, never a host interval."""

from __future__ import annotations

import ctypes
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from statistics import mean
from time import monotonic, sleep

import torch

from ..errors import MeasurementUnavailableError

WARMUP_CALLS = 10
CALLS_PER_ROUND = 64
_local = threading.local()
_subscription = threading.Lock()


@dataclass(frozen=True)
class KernelCapture:
    names: tuple
    samples: tuple
    launches: tuple = ()
    calls: tuple = ()


def profiling_active():
    if _subscription.locked():
        return True
    try:
        lib = ctypes.CDLL("libmspti.so")
        running = ctypes.c_uint8()
        if hasattr(lib, "msptiIsTracingSessionRunning"):
            return lib.msptiIsTracingSessionRunning(ctypes.byref(running)) == 0 and bool(running.value)
        from mspti import MsptiActivityKind

        return bool(lib.msptiActivityIsEnabled(MsptiActivityKind.MSPTI_ACTIVITY_KIND_KERNEL.value))
    except (ImportError, OSError, AttributeError):
        return False


class NoComputeKernels(MeasurementUnavailableError):
    """A reference containing only views or copies cannot be timed."""


class _Trace:
    """Hold the process-wide subscription only after the first measurement."""

    def __init__(self):
        self.records = []
        self.monitor = None

    def start(self):
        if self.monitor:
            return
        try:
            import mspti
        except ImportError as exc:
            raise MeasurementUnavailableError("MSPTI not installed") from exc
        if not _subscription.acquire(blocking=False):
            raise MeasurementUnavailableError("MSPTI already active")
        try:
            monitor = mspti.KernelMonitor()
            if monitor.start(self.records.append) != mspti.MsptiResult.MSPTI_SUCCESS:
                raise MeasurementUnavailableError("Cannot start MSPTI")
            self.monitor = monitor
        except BaseException:
            _subscription.release()
            raise

    def close(self):
        if self.monitor:
            try:
                self.monitor.stop()
            finally:
                self.monitor = None
                _subscription.release()

    def window(self, call, device, expected=0):
        torch.npu.synchronize(device)
        stream = _current_mspti_stream()
        if self.monitor and hasattr(self.monitor, "flush_all"):
            self.monitor.flush_all()
        self.start()
        self.records.clear()
        call()
        torch.npu.synchronize(device)
        if expected and hasattr(self.monitor, "flush_all"):
            deadline = monotonic() + 0.1
            while True:
                self.monitor.flush_all()
                if len(self.records) >= expected:
                    break
                if monotonic() >= deadline:
                    # Some runtimes deliver short captures only on stop.
                    self.close()
                    break
                sleep(0.001)
        else:
            self.close()
        records = sorted((k for k in self.records if not stream or (k.device_id, k.stream_id) == stream), key=lambda k: k.start)
        if not expected and not records:
            raise NoComputeKernels("no native compute kernels to compare")
        if (
            not records
            or (expected and len(records) != expected)
            or len({(k.device_id, k.stream_id) for k in records}) != 1
            or any(not k.type.startswith("KERNEL") or k.end <= k.start for k in records)
        ):
            self.close()
            raise MeasurementUnavailableError("Incomplete or ambiguous NPU kernel records")
        return records


@contextmanager
def tuning_session():
    if hasattr(_local, "trace"):
        yield
        return
    trace = _local.trace = _Trace()
    try:
        yield
    finally:
        del _local.trace
        trace.close()


def _round_order(count, iteration):
    start = iteration % count
    return tuple((start + i) % count for i in range(count))


def _summarize(records, names, rounds, batches, repeats, *, raw=False):
    samples = [[] for _ in names]
    launches = [[] for _ in names]
    calls = [[] for _ in names]
    pos = 0
    for r in range(rounds):
        times = [[] for _ in names]
        for b in range(batches):
            for i in _round_order(len(names), r * batches + b):
                for _ in range(repeats):
                    elapsed = []
                    for name in names[i]:
                        event = records[pos]
                        pos += 1
                        if event.name != name:
                            raise MeasurementUnavailableError(f"Expected {name}, observed {event.name}")
                        elapsed.append((event.end - event.start) / 1e6)
                    times[i].append(tuple(elapsed))
        for i, rows in enumerate(times):
            # Scheduling pauses occasionally dominate one invocation. Keep every
            # launch in that invocation together, including repeated kernels.
            if raw:
                calls[i].append(tuple(map(sum, rows)))
            else:
                rows.sort(key=sum)
                rows = rows[(len(rows) - 1) // 2 : len(rows) // 2 + 1]
            row = tuple(mean(col) for col in zip(*rows))
            samples[i].append(sum(row))
            launches[i].append(row)
    return KernelCapture(tuple(names), tuple(map(tuple, samples)), tuple(map(tuple, launches)), tuple(map(tuple, calls)))


def capture_kernel_plans(runners, inputs, device, rounds, *, raw=False, calls=None):
    batches, repeats = (1, CALLS_PER_ROUND) if raw else (4, 8)
    if calls is not None:
        if calls <= 0 or calls % repeats:
            raise ValueError(f"calls must be a positive multiple of {repeats}")
        batches = calls // repeats
    with tuning_session(), torch.npu.device(device):
        trace = _local.trace
        if not trace.monitor and profiling_active():
            raise MeasurementUnavailableError("another profiler is active")
        for fn in runners:
            for _ in range(WARMUP_CALLS):
                fn(*inputs)
        try:
            return _capture(trace, runners, inputs, device, rounds, batches, repeats, raw)
        except NoComputeKernels:
            raise
        except MeasurementUnavailableError:
            # Retry an ambiguous capture in isolation. Each window synchronizes
            # before and after submission, so neither inputs nor outputs escape.
            trace.close()
            if _current_mspti_stream() is None:
                raise
            with torch.npu.stream(torch.npu.Stream(device=device)):
                return _capture(trace, runners, inputs, device, rounds, batches, repeats, raw)


def _capture(trace, runners, inputs, device, rounds, batches, repeats, raw):
    names = []
    for fn in runners:
        known = tuple(k.name for k in getattr(fn, "kernel_reports", ()))
        if not known:
            known = tuple(k.name for k in trace.window(lambda: fn(*inputs), device))
        names.append(known)

    def run():
        for n in range(rounds * batches):
            for i in _round_order(len(names), n):
                for _ in range(repeats):
                    runners[i](*inputs)

    expected = sum(map(len, names)) * rounds * batches * repeats
    events = trace.window(run, device, expected)
    return _summarize(events, names, rounds, batches, repeats, raw=raw)


def measure_kernel_plans(runners, inputs, device, rounds, **kwargs):
    return capture_kernel_plans(runners, inputs, device, rounds, **kwargs).samples


def _current_mspti_stream():
    """Torch stream ordinals are distinct from runtime stream identifiers."""
    stream = torch.npu.current_stream()
    try:
        runtime = ctypes.CDLL("libruntime.so")
        stream_id = ctypes.c_int32()
        status = runtime.rtGetStreamId(ctypes.c_void_p(stream.npu_stream), ctypes.byref(stream_id))
        if not status:
            return stream.device_index, stream_id.value
    except (AttributeError, OSError):
        return None
