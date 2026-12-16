"""Steady-state timing for complete Transformer subgraphs and their operators."""

import math
import statistics

import torch

from tilelang.profiler import do_bench


_EVENT_SAMPLES = 101
_EVENT_WARMUPS = 10
_MAX_RELATIVE_RANGE = 0.02
_METHODS = ("event", "wall")


def summarize_variant(variant):
    """Add medians and repeatability checks to a row of round-level timings."""
    variant["timing_validity"] = {}
    for method in _METHODS:
        samples = variant[method + "_ms"]
        complete = len(samples) >= 3 and all(value is not None and math.isfinite(value) and value > 0 for value in samples)
        median = statistics.median(samples) if complete else None
        spread = (max(samples) - min(samples)) / median if complete else None
        valid = complete and spread <= _MAX_RELATIVE_RANGE
        variant["median_" + method + "_ms"] = median
        variant["timing_validity"][method] = {
            "valid": valid,
            "relative_range": spread,
            "reason": "valid" if valid else "missing, non-finite, or more than 2% variability",
        }


def _paired_ratio(numerator, denominator, method):
    if not all(row["timing_validity"][method]["valid"] for row in (numerator, denominator)):
        return None
    key = method + "_ms"
    ratios = [a / b for a, b in zip(numerator[key], denominator[key], strict=True)]
    if min(ratios) < 1 < max(ratios):
        return None
    return statistics.median(ratios)


def _measure_round(fn, device, method):
    if method == "wall":
        # TileLang times one complete invocation, synchronizing the device
        # before the host timestamp and again before stopping the clock.
        return do_bench(fn, device=device, backend="wall", warmup=10, rep=30, early_stop_baseline=None, return_mode="median")

    # Use the same warm cache as the wall measurements. TileLang's cold-cache
    # event profiler requires a driver L2 flush before each sample.
    with torch.npu.device(device):
        stream = torch.npu.current_stream(device)
        starts = [torch.npu.Event(enable_timing=True) for _ in range(_EVENT_SAMPLES)]
        ends = [torch.npu.Event(enable_timing=True) for _ in range(_EVENT_SAMPLES)]
        # Ascend allocates the underlying event on its first record.
        for event in starts + ends:
            event.record(stream)
        for _ in range(_EVENT_WARMUPS):
            fn()
        stream.synchronize()
        for start, end in zip(starts, ends):
            start.record(stream)
            fn()
            end.record(stream)
        stream.synchronize()
        return statistics.median(start.elapsed_time(end) for start, end in zip(starts, ends))


def benchmark_callables(cases, device, repeats=3, *, timer=None):
    """Time paired, zero-argument callables on the selected NPU.

    The event interval includes any stream idle time between host submissions.
    The wall samples include Python dispatch, allocations and synchronization.
    Each raw value is the median of one round's single-call measurements.
    """
    if repeats < 3:
        raise ValueError("benchmarking requires at least three complete rounds")
    if timer is None:
        timer = _measure_round
    scopes = {
        scope: {"variants": {name: {"event_ms": [], "wall_ms": []} for name in variants}, "eager_over_compiled": {}}
        for scope, variants in cases.items()
    }
    with torch.no_grad():
        for round_index in range(repeats):
            for scope, variants in cases.items():
                order = list(variants) if round_index % 2 == 0 else list(reversed(variants))
                for method in _METHODS:
                    for name in order:
                        sample = timer(variants[name], device, method)
                        # Use JSON null to preserve the slot of a missing timing.
                        value = sample if sample is not None and math.isfinite(sample) else None
                        scopes[scope]["variants"][name][method + "_ms"].append(value)
    for data in scopes.values():
        variants = data["variants"]
        for variant in variants.values():
            summarize_variant(variant)
        if "eager" in variants and "compiled" in variants:
            data["eager_over_compiled"] = {method: _paired_ratio(variants["eager"], variants["compiled"], method) for method in _METHODS}
        if "native_softmax" in variants:
            data["compiled_over_native_softmax"] = {
                method: _paired_ratio(variants["compiled"], variants["native_softmax"], method) for method in _METHODS
            }
    return {
        "protocol": {
            "rounds": repeats,
            "variant_order": "reversed on alternating rounds",
            "cache_flush": False,
            "event_boundary": "current NPU stream around one call, including gaps between kernel launches",
            "event_warmup_calls": _EVENT_WARMUPS,
            "event_samples_per_round": _EVENT_SAMPLES,
            "wall_boundary": "host elapsed time for one call through device synchronization",
            "wall_warmup_ms": 10,
            "wall_repeat_budget_ms": 30,
            "round_statistic": "median",
            "max_relative_range": _MAX_RELATIVE_RANGE,
            "speedup_statistic": "median of paired latency ratios with stable timings and consistent direction",
        },
        "scopes": scopes,
    }
