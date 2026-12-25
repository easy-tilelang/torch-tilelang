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
from .fusion import KernelComparison, SelectedRunner
from .scoring import TIMING_TOLERANCE, FusionDecision, clear_win as _clear_win, kernel_decision
from .validation import GraphValidationError, validate_runner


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


def _lookup(key, schedules):
    with _lock:
        cached = _cache.get(key)
    if cached is not None:
        return cached, "memory"
    path, digest = key
    if path is not None:
        values = schedule_cache.lookup(path, digest)
        if values and all(type(v) is int for v in values):
            for choice in schedules:
                if astuple(choice) == values:
                    return choice, "disk"
    return None, None


def _discard(key, cached):
    """Invalidate this failed choice without deleting a concurrent update."""
    with _lock:
        if _cache.get(key) == cached:
            _cache.pop(key)
    path, digest = key
    if path is not None:
        schedule_cache.discard(path, digest, astuple(cached))


@dataclass(frozen=True)
class _Trial:
    schedule: Schedule
    runner: Callable
    labels: tuple[str, ...]


class _Search:
    """Share compilation and validation across a cache probe and a fresh search."""

    def __init__(self, comparison, args, reference, compile_variant, pool):
        self.comparison = comparison
        self.args = args
        self.reference = reference
        self.compile_variant = compile_variant
        self.pool = pool
        self.attempted: dict[Schedule, _Trial | None] = {}
        self.notes = []

    def _validate(self, choice, prepared):
        try:
            runner, labels = prepared.result() if prepared is not None else self.compile_variant(choice)
        except Exception as error:
            record("event", "schedule", schedule=choice, error=str(error))
            self.notes.append(f"{choice} compile failed: {error}")
            return None
        if runner is None:
            return None
        try:
            validate_runner(runner, self.reference, self.args)
        except GraphValidationError as error:
            record("event", "schedule", runner=runner, schedule=choice, validation=str(error))
            self.notes.append(f"{choice} invalid: {error}")
            return None
        return _Trial(choice, runner, labels)

    def prepare(self, choices):
        pending = [s for s in choices if s not in self.attempted]
        prepared = {}
        if self.pool is not None and len(pending) > 1:
            prepared = self.pool.prepare_candidates(pending, self.compile_variant)
        for choice in pending:
            self.attempted[choice] = self._validate(choice, prepared.get(choice))
        return [self.attempted[s] for s in choices if self.attempted[s] is not None]

    def rank(self, trials, *, cached=None, source=None):
        if not trials or (cached is not None and trials[-1].schedule != cached):
            return None
        measure = measure_kernel_plans
        if cached is not None and len(trials) == 1:
            measure = partial(measure, accept_short=_clear_win)
        base, *samples = self.comparison.measure([trial.runner for trial in trials], self.args, measure)
        decisions = [kernel_decision(base, values) for values in samples]
        for trial, decision in zip(trials, decisions, strict=True):
            choice, runner = trial.schedule, trial.runner
            record("event", "schedule", runner=runner, schedule=choice, decision=decision,
                   kernels=runner.kernel_count, cache=source if choice == cached else None)
            status = "" if decision.accepted else f" ({decision.reason})"
            time = f"{median(decision.candidate_device_ms) * 1000:.3f}us" if decision.candidate_device_ms else "unavailable"
            self.notes.append(f"{choice}={time}/{runner.kernel_count}K{status}")
        # A weak cached schedule warrants the full search, even if the default won.
        if cached is not None and not decisions[-1].accepted:
            return None
        index = _winner(decisions, TIMING_TOLERANCE)
        return None if index is None else (trials[index], decisions[index])


def tune(plan: LoweredPlan, comparison: KernelComparison, args, reference, compile_variant, *, pool=None):
    """Measure a cache hit against the default, then search if the hit failed."""
    default = plan.default
    regular = tuple(search_space(default))
    recovery = tuple(_recovery_schedules(default))
    key = (schedule_cache.cache_path(), _key(plan, args))
    cached, source = _lookup(key, (*regular, *recovery))
    search = _Search(comparison, args, reference, compile_variant, pool)
    winner = None
    try:
        if cached is not None:
            # Regular hits must also compete with the default. A recovery hit
            # already exhausted regular resource budgets in a previous search.
            probe = (default, cached) if cached != default and cached in regular else (cached,)
            winner = search.rank(search.prepare(probe), cached=cached, source=source)
            if winner is None:
                _discard(key, cached)
                cached = None
        if winner is None:
            trials = search.prepare(regular)
            for choice in recovery:
                if trials:
                    break
                trials = search.prepare((choice,))
            winner = search.rank(trials)
    except MeasurementUnavailableError as error:
        search.notes.append(f"measurement unavailable: {error}")

    notes = ", ".join(search.notes)
    if winner is None:
        return SelectedRunner(comparison.selected.runner, FusionDecision(False, f"autotune rejected: {notes}")), ()
    trial, decision = winner
    record("event", "winner", runner=trial.runner, schedule=trial.schedule)
    _remember(key, trial.schedule)
    path, digest = key
    if path is not None and trial.schedule != cached:
        schedule_cache.store(path, digest, astuple(trial.schedule))
    mode = "search" if cached is None else f"{source} cache hit"
    reason = f"autotune {mode} chose {trial.schedule}, {notes}"
    return SelectedRunner(trial.runner, replace(decision, reason=reason)), trial.labels
