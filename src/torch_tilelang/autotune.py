"""Bounded horizontal schedule search using whole-partition NPU kernel time."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, astuple, dataclass, replace
import json
import sys
from functools import partial
from hashlib import sha256
from statistics import median
from threading import Lock

import tilelang
import torch
from tilelang import tvm

from . import schedule_cache
from .compat.profiler import measure_kernel_plans
from .config import GraphConfig
from .errors import MeasurementUnavailableError
from .fusion import FusionDecision, GraphValidationError, SelectedRunner, _kernel_decision, validate_runner


@dataclass(frozen=True)
class LoweredPlan:
    """Cache lookup needs legalized IR and target options, not executable kernels."""

    mod: tvm.IRModule
    config: GraphConfig


@dataclass(frozen=True)
class Schedule:
    width: int
    cores: int
    threads: int

    def __str__(self):
        return f"w{self.width}/c{self.cores}/t{self.threads}"


def search_space(default):
    """Vary one axis at a time to bound compilation cost across operator families."""
    yield default
    if default.width > 2:
        yield replace(default, width=(default.width + 1) // 2)
    # Limit the grid below the group width to test sharing cores across calls.
    if default.width > 1:
        yield replace(default, cores=max(1, default.width // 2))
    for threads in (default.threads // 2, default.threads * 2):
        if 32 <= threads <= 1024 and threads % 32 == 0:
            yield replace(default, threads=threads)


def _recovery_schedules(default):
    """Continue halving beyond the normal search only if no trial was viable."""
    width = (default.width + 1) // 2
    while width > 2:
        width = (width + 1) // 2
        yield replace(default, width=width)


def group_width(mod, attributes):
    return max((
        int(func.attrs.get(attr, 0))
        for func in mod.functions.values() if func.attrs is not None
        for attr in attributes
    ), default=0)


def schedule_module(mod, attributes, schedule):
    """Attach overrides only to participating PrimFuncs, preserving other kernels."""
    def annotate(func):
        if func.attrs is not None and any(func.attrs.get(attr) for attr in attributes):
            return func.with_attr({"tl.horizontal_cores": schedule.cores, "tl.horizontal_threads": schedule.threads})
        return func

    return tvm.IRModule({gv: annotate(func) for gv, func in mod.functions.items()}, attrs=mod.attrs)


# Never retain inputs, graphs or runners. A hit must pass validation and a
# fresh paired measurement before it can replace the current baseline.
_cache = OrderedDict()
_lock = Lock()


# Bump when the lowering, search space or scoring contract changes.
_CACHE_VERSION = 5


def _key(runner, args, config, default):
    tensors = [x for x in args if isinstance(x, torch.Tensor)]
    device = tensors[0].device
    name = torch.npu.get_device_name(device) if device.type == "npu" else device.type
    inputs = [(str(x.device), str(x.dtype), tuple(x.shape), x.stride(), x.storage_offset()) for x in tensors]
    versions = (torch.__version__, getattr(sys.modules.get("torch_npu"), "__version__", None),
                getattr(tilelang, "__version__", None), getattr(tvm, "__version__", None))
    signature = (_CACHE_VERSION, versions, name, inputs, asdict(config), astuple(default),
                 runner.mod.script(), str(getattr(runner, "config", "")))
    return sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()


def _remember(key, schedule):
    with _lock:
        _cache[key] = schedule
        _cache.move_to_end(key)
        if len(_cache) > 128:
            _cache.popitem(last=False)


def _winner(decisions, tolerance):
    """Prefer the earlier, simpler schedule inside the configured noise margin."""
    times = {i: median(d.candidate_device_ms) for i, d in enumerate(decisions) if d.accepted}
    if not times:
        return None
    fastest = min(times.values())
    return next(i for i, value in times.items() if value * (1 - tolerance) <= fastest)


def _clear_cache_win(samples, config):
    """Only shorten a repeatable win, well outside the selection noise margin."""
    margin = config.max_regression
    if any((max(series) - min(series)) > margin * median(series) for series in samples):
        return False
    # A staged comparison can choose either earlier plan as the reference.
    # The cached plan must beat both, in every round, with room to spare.
    return all(
        1 - trial / base > config.min_speedup + margin
        for series in samples[:-1]
        for base, trial in zip(series, samples[-1], strict=True)
    )


def tune(baseline, initial, labels, args, config, reference, default, compile_variant, *, comparison=None):
    regular = tuple(search_space(default))
    schedules = (*regular, *_recovery_schedules(default))
    path = schedule_cache.cache_path() if args[0].device.type == "npu" else None
    digest = _key(initial, args, config, default)
    key = (path, digest)
    with _lock:
        cached = _cache.get(key)
    source = "memory"
    if cached is None and path is not None:
        values = schedule_cache.lookup(path, digest)
        if values and all(type(v) is int for v in values) and Schedule(*values) in schedules:
            cached = Schedule(*values)
            source = "disk"
    if comparison is None:
        validate_runner(baseline, reference, args, config=config)
    notes = []
    validated = {}
    passes = [(cached,), schedules] if cached is not None else [schedules]
    for choices in passes:
        if cached is not None and choices is schedules:
            with _lock:
                if _cache.get(key) == cached:
                    _cache.pop(key)
            if path is not None:
                schedule_cache.discard(path, digest, astuple(cached))
        trials = []
        for index, choice in enumerate(choices):
            if index >= len(regular) and trials:
                break
            # A slow cache hit needs fresh timing, not another build or validation.
            if choice in validated:
                trials.append(validated[choice])
                continue
            try:
                if choice == default and not isinstance(initial, LoweredPlan):
                    runner, applied = initial, labels
                else:
                    runner, applied = compile_variant(choice)
            except Exception as error:
                notes.append(f"{choice} compile failed: {error}")
                continue
            if runner is None:
                continue
            try:
                validate_runner(runner, reference, args, config=config, check_aliases=baseline.has_transpose_views)
            except GraphValidationError as error:
                notes.append(f"{choice} invalid: {error}")
                continue
            validated[choice] = (choice, runner, applied)
            trials.append(validated[choice])
        if not trials:
            continue
        runners = [trial[1] for trial in trials]
        try:
            if comparison is not None:
                measure = measure_kernel_plans
                if choices is not schedules:
                    measure = partial(measure, accept_short=partial(_clear_cache_win, config=config))
                samples = comparison.measure(runners, args, config, measure)
            else:
                with torch.no_grad():
                    samples = measure_kernel_plans([baseline, *runners], args, args[0].device, config.benchmark_repeats)
        except MeasurementUnavailableError as error:
            notes.append(f"measurement unavailable: {error}")
            break
        decisions = [_kernel_decision(samples[0], values, config) for values in samples[1:]]
        for (choice, runner, _), decision in zip(trials, decisions, strict=True):
            status = "" if decision.accepted else f" ({decision.reason})"
            notes.append(f"{choice}={median(decision.candidate_device_ms) * 1000:.3f}us/{runner.kernel_count}K{status}")
        index = _winner(decisions, config.max_regression)
        if index is not None:
            choice, runner, applied = trials[index]
            _remember(key, choice)
            if path is not None and choices is schedules:
                schedule_cache.store(path, digest, astuple(choice))
            mode = f"{source} cache hit" if choices is not schedules else "search"
            reason = f"autotune {mode} chose {choice}, " + ", ".join(notes)
            return SelectedRunner(runner, replace(decisions[index], reason=reason)), applied
    return SelectedRunner(baseline, FusionDecision(False, "autotune rejected: " + ", ".join(notes))), labels
