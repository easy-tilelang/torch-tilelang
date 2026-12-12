"""Keep missing profiling evidence distinct from device execution failures."""

from tilelang.profiler import do_bench

from ..errors import MeasurementUnavailableError

try:
    from tilelang.profiler.errors import ProfileUnavailableError
except ModuleNotFoundError as error:
    if error.name != "tilelang.profiler.errors":
        raise
    ProfileUnavailableError = None

_UNAVAILABLE_ERRORS = (ProfileUnavailableError,) if ProfileUnavailableError is not None else ()


def measure(runner, inputs, device, backend: str) -> float:
    """Use TileLang timing and translate only its typed unavailable result."""
    if backend == "msprof" and ProfileUnavailableError is None:
        raise MeasurementUnavailableError(
            "msprof is unavailable with this TileLang build: typed profile errors are unsupported; use event timing"
        )
    try:
        return do_bench(
            lambda: runner(*inputs),
            device=device,
            backend=backend,
            warmup=10,
            rep=30,
            early_stop_baseline=None,
            return_mode="median",
        )
    except _UNAVAILABLE_ERRORS as error:
        raise MeasurementUnavailableError(str(error)) from error


def _kernel_samples(events, counts, repeats, batches):
    """Split one stream's ordered kernel records into paired rounds, in ms per call."""
    import math

    hardware = {
        e["pid"] for e in events
        if e.get("name") == "process_name" and e.get("args", {}).get("name") == "Ascend Hardware"
    }
    kernels = [
        e for e in events if e.get("pid") in hardware and e.get("ph") == "X"
        and e.get("args", {}).get("Task Type", "").startswith("KERNEL")
    ]
    if min(counts) <= 0 or len(kernels) != sum(counts) * repeats * batches:
        raise MeasurementUnavailableError("missing or extra NPU kernels")
    if len({(e["pid"], e["tid"]) for e in kernels}) != 1:
        raise MeasurementUnavailableError("ambiguous multi-stream NPU trace")
    kernels.sort(key=lambda e: float(e["ts"]))
    samples = ([], [])
    names = [None, None]
    cursor = 0
    for index in range(repeats):
        for version in (index % 2, 1 - index % 2):
            count = counts[version]
            total = 0.0
            for _ in range(batches):
                group = kernels[cursor:cursor + count]
                cursor += count
                sequence = tuple(e["name"] for e in group)
                if names[version] is None:
                    names[version] = sequence
                elif sequence != names[version]:
                    raise MeasurementUnavailableError("inconsistent NPU kernel sequence")
                for event in group:
                    duration = float(event["dur"])
                    if not math.isfinite(duration) or duration <= 0:
                        raise MeasurementUnavailableError("invalid NPU kernel duration")
                    total += duration
            samples[version].append(total / (1000 * batches))
    return tuple(map(tuple, samples))


def measure_kernel_pair(baseline, candidate, inputs, device, repeats):
    """Collect both plans in one trace, excluding host gaps, events and warmup."""
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import torch
    from torch_npu.profiler import ProfilerActivity, profile, tensorboard_trace_handler

    runners = (baseline, candidate)
    counts = tuple(runner.kernel_count for runner in runners)
    batches = 64
    with torch.npu.device(device), TemporaryDirectory() as tmp:
        for _ in range(10):
            for runner in runners:
                runner(*inputs)
        torch.npu.synchronize()
        trace = Path(tmp) / "kernels.json"
        with profile(
            activities=[ProfilerActivity.NPU],
            on_trace_ready=tensorboard_trace_handler(tmp, analyse_flag=False),
        ) as prof:
            for index in range(repeats):
                for version in (index % 2, 1 - index % 2):
                    for _ in range(batches):
                        runners[version](*inputs)
            torch.npu.synchronize()
        prof.export_chrome_trace(str(trace))
        try:
            data = json.loads(trace.read_bytes())
            events = data if isinstance(data, list) else data["traceEvents"]
            return _kernel_samples(events, counts, repeats, batches)
        except (OSError, KeyError, ValueError, TypeError) as error:
            raise MeasurementUnavailableError(f"invalid NPU trace: {error}") from error
