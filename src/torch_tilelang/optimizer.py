"""Build, verify and compare complete realizations of one pure region."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from statistics import median

import torch

from . import autotune, semantics
from .compat import profiler
from .device import Schedule, alternatives, signature
from .errors import MeasurementUnavailableError, UnsupportedGraphError
from .guards import check_precision
from .ir import reachable
from .planning import Policy, plan, MATRIX
from .runtime import TorchGraphRunner
from .selection import FusionDecision, decide, validate


@dataclass
class Result:
    runner: TorchGraphRunner
    decision: FusionDecision
    comparison: FusionDecision | None = None
    native_names: tuple = ()
    warnings: list = field(default_factory=list)
    trials: list = field(default_factory=list)
    baseline: TorchGraphRunner | None = None
    retry_measurement: bool = False
    launch_device_ms: tuple[tuple[float, ...], ...] = ()

    @property
    def native(self):
        return self.comparison is not None and not self.comparison.accepted and bool(self.comparison.candidate_device_ms)


def _strategies(graph, schedule):
    nodes = tuple(reachable(graph))
    ops = [v.op for v in nodes]
    policy = Policy(inline=True, bags=32, sparse=True, normalize=True)
    yield policy, schedule
    matrix_cast = any(v.op == "cast" and v.args[0].op in MATRIX for v in nodes)
    if any(op in MATRIX for op in ops) and ("relu" in ops or "add" in ops or matrix_cast):
        yield replace(policy, matrix=False), schedule
    if ops.count("bag") > 1:
        yield replace(policy, bags=2), schedule
    elif len(ops) > 1:
        yield replace(policy, parallel_maps=True), schedule
    for settings in alternatives(nodes, schedule):
        yield policy, settings


def _identity(groups):
    return tuple(signature(g) for g in groups)


def _select(result, options, inputs, device, cache_key, *, debug=False):
    if len(options) == 1:
        return
    runners = [r for _, r in options]
    try:
        if debug:
            capture = profiler.capture_kernel_plans(runners, inputs, device, 3)
            times = capture.samples
        else:
            times = profiler.measure_kernel_plans(runners, inputs, device, 3)
    except MeasurementUnavailableError as exc:
        result.retry_measurement = True
        result.decision = FusionDecision(False, f"measurement unavailable: {exc}")
        return
    baseline = result.baseline
    identity = _identity(baseline.program.groups)
    alternatives = []
    for (index, runner), row in zip(options[1:], times[1:], strict=True):
        same = _identity(runner.program.groups) == identity
        decision = decide(times[0], row, schedule=same)
        result.trials.append((index, runner.kernel_count, decision, same))
        alternatives.append((index, runner, decision))
    index, winner, decision = min(
        alternatives, key=lambda item: (not item[2].accepted, median(item[2].candidate_device_ms or (float("inf"),)))
    )
    result.decision = decision
    if decision.accepted:
        result.runner = winner
        if cache_key:
            autotune.hint(cache_key, index)
    if debug and capture.launches:
        # Strategies can be reordered or skipped. The trace follows the actual runners.
        position = next(i for i, runner in enumerate(runners) if runner is result.runner)
        result.launch_device_ms = capture.launches[position]


def _candidates(graph, base, schedule, config, pool, result, inputs, expected, device):
    seen = {_identity(base): {schedule}}
    code = {result.baseline.program.functions}
    options = [(None, result.baseline)]
    strategies = list(enumerate(_strategies(graph, schedule)))
    cache_key = None
    if sum(v.op == "bag" for v in reachable(graph)) > 1:
        cache_key = autotune.key(base, result.baseline.backend_context, schedule.cores)
        cached = autotune.hint(cache_key)
        strategies.sort(key=lambda item: item[0] != cached)
    for index, (policy, settings) in strategies:
        variant, groups = plan(graph, policy)
        previous = seen.setdefault(_identity(groups), set())
        if settings in previous:
            continue
        previous.add(settings)
        try:
            program = pool.lower(variant, groups, settings)
            if program.functions in code:
                continue
            code.add(program.functions)
            runner = TorchGraphRunner(program, config, pool)
        except Exception as error:
            result.warnings.append(f"candidate build failed: {error}")
            continue
        actual = runner(*inputs)
        try:
            validate(actual, expected, inputs)
        except AssertionError as error:
            result.warnings.append(f"candidate validation failed: {error}")
            continue
        options.append((index, runner))
    _select(result, options, inputs, device, cache_key, debug=config.debug)


def prepare(reference, inputs, device, config, pool):
    graph = semantics.trace(reference, inputs, matrix_matmul_only=True)
    nodes = tuple(reachable(graph))
    matrix_types = {v.spec.dtype for v in nodes if v.op in MATRIX}
    check_precision(matrix_types, device)
    cores = torch.npu.get_device_properties(device).vector_core_num
    schedule = Schedule(cores=cores).for_device(nodes, device)
    graph, base = plan(graph)
    try:
        baseline = TorchGraphRunner(pool.lower(graph, base, schedule), config, pool)
    except UnsupportedGraphError as exc:
        raise RuntimeError("failed to construct the baseline kernels") from exc
    result = Result(baseline, FusionDecision(False, "no distinct fusion proposal"), baseline=baseline)
    expected = reference(*inputs)
    validate(baseline(*inputs), expected, inputs)
    if not baseline.kernel_count:
        return result
    _candidates(graph, base, schedule, config, pool, result, inputs, expected, device)
    if config.compare_native:
        try:
            reference.kernel_count = None
            sample = profiler.capture_kernel_plans((result.runner, reference), inputs, device, 3, calls=64)
            result.comparison = decide(sample.samples[1], sample.samples[0], native=True)
            result.native_names = sample.names[1]
            if config.debug and result.comparison.candidate_device_ms:
                result.launch_device_ms = sample.launches[0] if not result.native and sample.launches else ()
        except profiler.NoComputeKernels as exc:
            result.comparison = FusionDecision(False, str(exc))
        except MeasurementUnavailableError as exc:
            result.retry_measurement = True
            result.comparison = FusionDecision(False, f"measurement unavailable: {exc}")
    return result
