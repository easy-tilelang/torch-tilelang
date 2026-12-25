"""Build Relax fusion candidates and compare validated device plans."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import statistics

import torch
from tilelang import tvm
from tvm import relax, tirx

from .compat import profiler
from .debug import record
from .errors import MeasurementUnavailableError
from .layout import compute_device
from .lowering.elementwise import relu
from .lowering.matrix import linear_nt
from .ops.matching import FLOAT_DTYPES, match_buffers, matches_te
from .scoring import (
    MEASUREMENT_ROUNDS, MIN_SPEEDUP_VS_TORCH, FusionDecision, clear_win as _clear_win, kernel_decision as _kernel_decision,
)
from .validation import (
    GraphValidationError, _assert_outputs_close as _assert_outputs_close, output_reduction_flags as output_reduction_flags,
    validate_runner,
)


def group_operations(mod: tvm.IRModule) -> tvm.IRModule:
    """Return the original module by identity when FuseOps found no work."""
    grouped = tvm.transform.Sequential([relax.transform.AnnotateTIROpPattern(), relax.transform.FuseOps()])(mod)
    # FuseTIR may simplify aliases even without a group. Avoid timing duplicates.
    if any(isinstance(fn, relax.Function) and fn.attrs and fn.attrs.get("Primitive") for fn in grouped.functions.values()):
        return grouped
    return mod


def lower_groups(original, grouped, label="FuseOps + FuseTIR") -> tvm.IRModule:
    """Lower a grouping to TIR. Target scheduling still has to prove it legal."""
    fused = tvm.transform.Sequential([relax.transform.FuseTIR(), relax.transform.DeadCodeElimination()])(grouped)
    record("fused", original, grouped, fused, label)
    return fused


def make_fusion_candidate(mod: tvm.IRModule) -> tvm.IRModule:
    grouped = group_operations(mod)
    return mod if grouped is mod else lower_groups(mod, grouped)


def partial_fusion_candidate(mod, grouped, rejected):
    """Inline only the groups the target rejected after layout specialization."""
    # FuseTIR preserves each primitive function's symbol. Use it to identify
    # the group in this very same IR, never to classify the computation.
    groups = {
        gv: fn for gv, fn in grouped.functions.items()
        if isinstance(fn, relax.Function) and fn.attrs and fn.attrs.get("Primitive")
    }
    if not rejected or not rejected < {gv.name_hint for gv in groups}:
        return None
    split = {gv: fn for gv, fn in groups.items() if gv.name_hint in rejected}
    grouped["main"] = grouped["main"].inline_functions(split)
    remaining = relax.transform.DeadCodeElimination()(grouped)
    return lower_groups(mod, remaining, "Partial fusion")


def linear_relu_candidate(mod: tvm.IRModule) -> tvm.IRModule | None:
    """Find direct projection/activation pairs by their imported computations."""
    from tvm.relax.dpl.pattern import is_call_tir

    # DPL addresses callees by symbol. Classify each callee by its ABI and
    # canonical TE body before constructing any symbolic pattern.
    matrix = (2, FLOAT_DTYPES)
    linear = None
    activations = []
    for gv, func in mod.functions.items():
        if not isinstance(func, tirx.PrimFunc):
            continue
        if len(func.params) == 2:
            if match_buffers(func, matrix, matrix) and matches_te(func, relu):
                activations.append(gv.name_hint)
            continue
        bias = ((1, FLOAT_DTYPES),) if len(func.params) == 4 else ()
        if match_buffers(func, matrix, matrix, *bias, matrix) and matches_te(func, linear_nt):
            call = is_call_tir(gv.name_hint)
            linear = call if linear is None else linear | call

    if linear is None or not activations:
        return None
    patterns = [("tilelang.linear_relu", is_call_tir(name, [linear])) for name in sorted(activations)]
    grouped = relax.transform.FuseOpsByPattern(patterns)(mod)
    fused = lower_groups(mod, grouped, "Linear + ReLU")
    return fused if kernel_count(fused) < kernel_count(mod) else None


def kernel_count(mod: tvm.IRModule) -> int:
    """Count actual call sites, rather than unused PrimFunc definitions."""
    count = 0

    def visit(expr):
        nonlocal count
        if isinstance(expr, relax.Call) and isinstance(expr.op, tvm.ir.Op) and expr.op.name == "relax.call_tir":
            count += 1

    relax.analysis.post_order_visit(mod["main"].body, visit)
    return count


class SelectedRunner:
    """A selected callable with inspectable correctness/performance evidence."""

    def __init__(self, runner: Callable, decision: FusionDecision):
        self.runner = runner
        self.fusion_decision = decision
        self.backend_decision: FusionDecision | None = None
        self.measurement_pending = False

    def __call__(self, *args):
        return self.runner(*args)

    def __getattr__(self, name):
        return getattr(self.runner, name)

    def measure(self, plans, inputs, measure, **kwargs):
        """Accumulate retry requests across all stages of partition selection."""
        try:
            with torch.no_grad():
                return measure(plans, inputs, compute_device(inputs), MEASUREMENT_ROUNDS, **kwargs)
        except MeasurementUnavailableError as error:
            self.measurement_pending |= error.retryable
            raise


def _preferred_kernels(groups, primary, alternate):
    """Use paired rounds, summing all occurrences of a shared kernel."""
    def times(series, positions):
        return tuple(map(sum, zip(*(series[i] for i in positions), strict=True)))

    return {key for key, positions in groups.items()
            if _kernel_decision(times(primary, positions), times(alternate, positions), same_graph=True).accepted}


def _validated_schedule(pool, runner, reference, args, *choices):
    try:
        alternate = pool.alternative(runner, *choices)
    except Exception as error:
        record("event", "schedule compilation", error=f"{type(error).__name__}: {error}")
        return None
    if alternate is not None:
        try:
            validate_runner(alternate, reference, args)
        except GraphValidationError as error:
            record("event", "schedule validation", runner=alternate, error=str(error))
            return None
    return alternate


def _best_schedules(graphs, alternatives, samples):
    """Apply the noise threshold once per variant against its original graph."""
    winners = list(zip(graphs, samples))
    for offset, (index, runner) in enumerate(alternatives, len(graphs)):
        trial = samples[offset]
        decision = _kernel_decision(samples[index], trial, same_graph=True)
        record("event", "elementwise schedule", runner=runner, decision=decision)
        if decision.accepted and statistics.median(trial) < statistics.median(winners[index][1]):
            winners[index] = runner, trial
    return winners


class KernelComparison:
    """Measure validated graph and schedule candidates on one trace with later trials."""

    def __init__(self, selected):
        self.selected = selected
        self.fusions = []
        self.alternatives = []

    def _graphs(self):
        return [self.selected.runner, *(runner for runner, _ in self.fusions)]

    def _mixes(self, groups, runner, alternative, args):
        """Propose substitutions. Only timing the full partition can select one."""
        if len(groups) < 2:
            return []
        if len(groups) == 2:
            return [{key} for key in groups]
        try:
            pilot = self.selected.measure((runner, alternative), args, profiler.capture_kernel_plans, accept_short=lambda _: True)
        except MeasurementUnavailableError as error:
            record("event", "schedule pilot", error=str(error))
            return []
        choices = _preferred_kernels(groups, *pilot.launch_samples)
        return [choices] if 0 < len(choices) < len(groups) else []

    def add_schedules(self, pool, reference, args):
        """At most three challengers per graph, regardless of launch count."""
        for index, runner in enumerate(self._graphs()):
            alternative = _validated_schedule(pool, runner, reference, args)
            if alternative is None:
                continue
            self.alternatives.append((index, alternative))
            groups = pool.schedule_groups(runner)
            for choices in self._mixes(groups, runner, alternative, args):
                mixed = _validated_schedule(pool, runner, reference, args, choices)
                if mixed is not None:
                    self.alternatives.append((index, mixed))
                    record("event", "mixed schedule", runner=mixed, changed=len(choices), groups=len(groups))

    def _select_graph(self, winners):
        """Every grouping must beat the same unfused plan, including its best schedule."""
        self.selected.runner, base = winners[0]
        best = base
        for (runner, times), (_, retry) in zip(winners[1:], self.fusions, strict=True):
            decision = _kernel_decision(base, times)
            if retry:
                decision = replace(decision, reason=f"{retry}: {decision.reason}")
            record("event", "initial fusion", runner=runner, decision=decision)
            if decision.accepted and statistics.median(times) < statistics.median(best):
                self.selected.runner, best = runner, times
                self.selected.fusion_decision = decision
            elif not self.selected.fusion_decision.accepted:
                self.selected.fusion_decision = decision
        return best

    def measure(self, trials, args, measure):
        runners = self._graphs()
        plans = [*runners, *(runner for _, runner in self.alternatives)]
        all_plans = [*plans, *trials]
        samples = self.selected.measure(all_plans, args, measure)
        record("samples", all_plans, samples)
        winners = _best_schedules(runners, self.alternatives, samples)
        base = self._select_graph(winners)
        self.fusions.clear()
        self.alternatives.clear()
        return base, *samples[len(plans):]

    def finish(self, args):
        """No horizontal trial reached measurement. Resolve the first stage alone."""
        if self.fusions or self.alternatives:
            try:
                self.measure([], args, profiler.measure_kernel_plans)
            except MeasurementUnavailableError as error:
                self.selected.fusion_decision = FusionDecision(False, f"measurement unavailable: {error}")
                self.fusions.clear()
                self.alternatives.clear()
        return self.selected


def select_fusion(baseline, candidate, example_inputs, *, reference=None) -> SelectedRunner:
    """Compare a rewrite against an already validated partition plan."""
    try:
        validate_runner(candidate, baseline if reference is None else reference, example_inputs)
    except GraphValidationError as error:
        return SelectedRunner(baseline, FusionDecision(False, str(error)))
    selected = SelectedRunner(baseline, FusionDecision(False, "baseline"))
    plans = [baseline, candidate]
    try:
        samples = selected.measure(plans, example_inputs, profiler.measure_kernel_plans)
    except MeasurementUnavailableError as error:
        selected.fusion_decision = FusionDecision(False, f"measurement unavailable: {error}")
    else:
        record("samples", plans, samples)
        selected.fusion_decision = _kernel_decision(*samples)
        if selected.fusion_decision.accepted:
            selected.runner = candidate
    return selected


def compare_native(selected, reference, inputs, device, *, pool=None):
    """Time a lone launch's schedules alongside Torch in one capture."""
    from .runtime import NativeRunner

    native = NativeRunner(reference, selected.reshape_inputs, device)
    alternatives = []
    if pool is not None:
        alternative = _validated_schedule(pool, selected.runner, reference, inputs)
        if alternative is not None:
            alternatives.append((0, alternative))
    plans = [selected.runner, *(runner for _, runner in alternatives), native]
    try:
        capture = selected.measure(
            plans, inputs, profiler.capture_kernel_plans,
            accept_short=lambda times: _clear_win(times, native=True),
        )
    except MeasurementUnavailableError as error:
        decision = FusionDecision(False, f"measurement unavailable: {error}")
    else:
        native.kernel_names = capture.names[-1]
        record("samples", plans, capture.samples)
        (selected.runner, compiled_ms), = _best_schedules([selected.runner], alternatives, capture.samples)
        decision = _kernel_decision(capture.samples[-1], compiled_ms, min_speedup=MIN_SPEEDUP_VS_TORCH, aggregate=statistics.mean)
    selected.backend_decision = decision
    record("event", "Torch vs TileLang", runner=selected.runner, decision=decision, native_kernels=native.kernel_count)
    if decision.baseline_device_ms and not decision.accepted:
        selected.runner = native
