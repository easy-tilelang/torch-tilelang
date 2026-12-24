"""Bounded horizontal schedule search using whole-partition NPU kernel time."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import astuple, dataclass, replace
import json
import sys
from functools import partial
from hashlib import sha256
from statistics import median
from threading import Lock

import tilelang
import torch
from tilelang import tvm

from .debug import record
from .layout import compute_device
from . import schedule_cache
from .compat.profiler import measure_kernel_plans
from .config import GraphConfig, device_vector_cores
from .errors import MeasurementUnavailableError
from .fusion import (
    TIMING_TOLERANCE, FusionDecision, GraphValidationError, KernelComparison, SelectedRunner, _clear_win, _kernel_decision, validate_runner,
)


@dataclass(frozen=True)
class Schedule:
    width: int
    cores: int
    threads: int
    vector_width: int = 0

    def __str__(self):
        suffix = f"/v{self.vector_width}" if self.vector_width else ""
        return f"w{self.width}/c{self.cores}/t{self.threads}{suffix}"


@dataclass(frozen=True)
class LoweredPlan:
    """A legalized graph and its default schedule, ready for cache lookup."""

    mod: tvm.IRModule
    config: GraphConfig
    default: Schedule


def _thread_variants(default):
    for threads in (default.threads // 2, default.threads * 2):
        if 32 <= threads <= 1024 and threads % 32 == 0:
            yield replace(default, threads=threads)


def _base_schedules(default):
    """Vary one axis at a time to bound compilation cost across operator families."""
    yield default
    if default.width > 2:
        yield replace(default, width=(default.width + 1) // 2)
    # Limit the grid below the group width to test sharing cores across calls.
    if default.width > 1:
        yield replace(default, cores=max(1, default.width // 2))
    yield from _thread_variants(default)


def search_space(default):
    """Cover scalar/thread interactions without multiplying all search axes."""
    yield from _base_schedules(default)
    if default.vector_width > 1:
        if default.cores >= 2 * default.width:
            yield replace(default, cores=default.cores // 2)
        scalar = replace(default, vector_width=1)
        yield scalar
        yield from _thread_variants(scalar)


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


# Each opted-in rule owns the legality check for its own PrimFunc ABI.
VectorWidth = Callable[[tvm.tirx.PrimFunc, int], int]
HorizontalRules = Mapping[str, VectorWidth | None]


def group_vector_width(mod, rules: HorizontalRules, requested):
    """Return zero for plans with no vector-aware horizontal rules."""
    return max((
        resolve(func, requested)
        for func in mod.functions.values() if func.attrs is not None
        for attr, resolve in rules.items() if resolve is not None and func.attrs.get(attr)
    ), default=0)


def schedule_module(mod, rules: HorizontalRules, schedule):
    """Apply the shared resource budget and each operator's legal lane count."""
    def annotate(func):
        if func.attrs is None:
            return func
        for attr, resolve in rules.items():
            if func.attrs.get(attr):
                overrides = {"tl.horizontal_cores": schedule.cores, "tl.horizontal_threads": schedule.threads}
                if resolve is not None and schedule.vector_width:
                    overrides["tl.horizontal_vector_width"] = resolve(func, schedule.vector_width)
                return func.with_attr(overrides)
        return func

    return tvm.IRModule({gv: annotate(func) for gv, func in mod.functions.items()}, attrs=mod.attrs)


# Never retain inputs, graphs or runners. A hit must pass validation and a
# fresh paired measurement before it can replace the current baseline.
_cache = OrderedDict()
_lock = Lock()


# Bump when the lowering, search space or scoring contract changes.
_CACHE_VERSION = 14


def _key(plan: LoweredPlan, args):
    device = compute_device(args)
    name = torch.npu.get_device_name(device) if device.type == "npu" else device.type
    inputs = [(str(x.device), str(x.dtype), tuple(x.shape), x.stride(), x.storage_offset()) for x in args]
    versions = (torch.__version__, getattr(sys.modules.get("torch_npu"), "__version__", None),
                getattr(tilelang, "__version__", None), getattr(tvm, "__version__", None))
    signature = (_CACHE_VERSION, versions, name, device_vector_cores(device), inputs, plan.config.target,
                 astuple(plan.default), plan.mod.script())
    return sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()


def _remember(key, schedule):
    with _lock:
        _cache[key] = schedule
        _cache.move_to_end(key)
        if len(_cache) > 128:
            _cache.popitem(last=False)


def _winner(decisions, tolerance):
    """Prefer the earlier, simpler schedule inside the timing tolerance."""
    times = {i: median(d.candidate_device_ms) for i, d in enumerate(decisions) if d.accepted}
    if not times:
        return None
    fastest = min(times.values())
    return next(i for i, value in times.items() if value * (1 - tolerance) <= fastest)


def tune(plan: LoweredPlan, comparison: KernelComparison, args, reference, compile_variant, *, pool=None):
    """Compare validated variants with the partition's pending or selected plan."""
    default = plan.default
    regular = tuple(search_space(default))
    schedules = (*regular, *_recovery_schedules(default))
    path = schedule_cache.cache_path()
    digest = _key(plan, args)
    key = (path, digest)
    with _lock:
        cached = _cache.get(key)
    source = "memory"
    if cached is None and path is not None:
        values = schedule_cache.lookup(path, digest)
        if values and all(type(v) is int for v in values):
            cached = next((choice for choice in schedules if astuple(choice) == values), None)
            source = "disk"
    notes = []
    attempted = {}
    passes = [schedules]
    if cached is not None:
        # A rewrite can beat the unfused baseline even with a poor schedule.
        # Keep the default first for the same tie-break as a full search.
        # Recovery choices already exhausted the regular resource budgets.
        probe = (default, cached) if cached != default and cached in regular else (cached,)
        passes.insert(0, probe)
    for choices in passes:
        searching = choices is schedules
        if cached is not None and searching:
            with _lock:
                if _cache.get(key) == cached:
                    _cache.pop(key)
            if path is not None:
                schedule_cache.discard(path, digest, astuple(cached))
        trials = []
        prepared = {}
        if pool is not None and len(choices) > 1:
            batch = regular if searching else choices
            prepared = pool.prepare_candidates((c for c in batch if c not in attempted), compile_variant)
        for index, choice in enumerate(choices):
            if index >= len(regular) and trials:
                break
            # Reuse validation results, including failed builds, within this search.
            if choice in attempted:
                if attempted[choice] is not None:
                    trials.append(attempted[choice])
                continue
            attempted[choice] = None
            try:
                runner, applied = prepared[choice].result() if choice in prepared else compile_variant(choice)
            except Exception as error:
                record("event", "schedule", schedule=choice, error=str(error))
                notes.append(f"{choice} compile failed: {error}")
                continue
            if runner is None:
                continue
            try:
                validate_runner(runner, reference, args)
            except GraphValidationError as error:
                record("event", "schedule", runner=runner, schedule=choice, validation=str(error))
                notes.append(f"{choice} invalid: {error}")
                continue
            attempted[choice] = (choice, runner, applied)
            trials.append(attempted[choice])
        if not trials or (not searching and attempted[cached] is None):
            continue
        runners = [trial[1] for trial in trials]
        try:
            measure = measure_kernel_plans
            if not searching and len(trials) == 1:
                measure = partial(measure, accept_short=_clear_win)
            samples = comparison.measure(runners, args, measure)
        except MeasurementUnavailableError as error:
            notes.append(f"measurement unavailable: {error}")
            break
        decisions = [_kernel_decision(samples[0], values) for values in samples[1:]]
        for (choice, runner, _), decision in zip(trials, decisions, strict=True):
            record("event", "schedule", runner=runner, schedule=choice, decision=decision,
                   kernels=runner.kernel_count, cache=source if not searching and choice == cached else None)
            status = "" if decision.accepted else f" ({decision.reason})"
            notes.append(f"{choice}={median(decision.candidate_device_ms) * 1000:.3f}us/{runner.kernel_count}K{status}")
        # A cache entry that fails against the baseline warrants a full search.
        if not searching and not decisions[-1].accepted:
            continue
        index = _winner(decisions, TIMING_TOLERANCE)
        if index is not None:
            choice, runner, applied = trials[index]
            record("event", "winner", runner=runner, schedule=choice)
            _remember(key, choice)
            if path is not None and (searching or choice != cached):
                schedule_cache.store(path, digest, astuple(choice))
            mode = "search" if searching else f"{source} cache hit"
            reason = f"autotune {mode} chose {choice}, " + ", ".join(notes)
            return SelectedRunner(runner, replace(decisions[index], reason=reason)), applied
    return SelectedRunner(comparison.selected.runner, FusionDecision(False, "autotune rejected: " + ", ".join(notes))), ()
