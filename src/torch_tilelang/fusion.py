"""Conservative TIR fusion and measured selection for Torch graph execution.

Relax owns grouping and buffer substitution.  The Ascend scheduler must still
prove that each resulting PrimFunc has a supported local execution schedule;
FuseTIR alone does not establish on-chip placement.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import re
import statistics
from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch.utils import _pytree

from tilelang import tvm
from tvm import relax, tirx

from .debug import record
from .compat import profiler
from .errors import MeasurementUnavailableError
from .layout import compute_device, storage_op


# Compare paired device samples. Allow limited variation around the minimum gain.
MEASUREMENT_ROUNDS = 3
MIN_SPEEDUP = 0.05
MIN_SPEEDUP_VS_TORCH = 0.03
TIMING_TOLERANCE = 0.02


class GraphValidationError(RuntimeError):
    """A compiled graph disagrees with its Torch reference."""


def make_fusion_candidate(mod: tvm.IRModule) -> tvm.IRModule:
    """Group pure call_tir producers, returning the original module if no group forms.

    This deliberately uses the TVM revision shipped with TileLang instead of
    importing the reference PR's copied FuseTIR or scheduled-block canonicalizer.
    VF regions do not exist yet, so this pass cannot flatten their boundaries.
    Unsupported fused groups are rejected by target scheduling and the caller
    retains its independently compiled baseline.
    """
    grouped = tvm.transform.Sequential([relax.transform.AnnotateTIROpPattern(), relax.transform.FuseOps()])(mod)
    # FuseTIR can simplify aliases even without a fusion group. Check what
    # FuseOps grouped before those changes disguise a duplicate plan.
    if not any(isinstance(fn, relax.Function) and fn.attrs and fn.attrs.get("Primitive")
               for fn in grouped.functions.values()):
        return mod
    fused = tvm.transform.Sequential([relax.transform.FuseTIR(), relax.transform.DeadCodeElimination()])(grouped)
    record("fused", mod, grouped, fused, "FuseOps + FuseTIR")
    return fused


def linear_relu_candidate(mod: tvm.IRModule) -> tvm.IRModule | None:
    """Retry only Linear -> ReLU pairs when broader groups cannot be scheduled."""
    from tvm.relax.dpl.pattern import is_call_tir

    # Relax appends numeric suffixes to distinct shapes of the same TE op.
    names = sorted(gv.name_hint for gv, f in mod.functions.items() if isinstance(f, tirx.PrimFunc))
    linear = None
    for name in names:
        if re.fullmatch(r"linear_nt[0-9]*", name):
            call = is_call_tir(name)
            linear = call if linear is None else linear | call
    if linear is None:
        return None
    patterns = [
        ("tilelang.linear_relu", is_call_tir(name, [linear]))
        for name in names if re.fullmatch(r"relu[0-9]*", name)
    ]
    if not patterns:
        return None
    grouped = relax.transform.FuseOpsByPattern(patterns)(mod)
    fused = relax.transform.DeadCodeElimination()(relax.transform.FuseTIR()(grouped))
    record("fused", mod, grouped, fused, "Linear + ReLU")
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


def _has_reduction(func: tirx.PrimFunc) -> bool:
    found = False

    def visit(node):
        nonlocal found
        if isinstance(node, tirx.SBlock) and any(iv.iter_type == tirx.IterVar.CommReduce for iv in node.iter_vars):
            found = True

    tirx.stmt_functor.post_order_visit(func.body, visit)
    return found


def has_reduction(mod: tvm.IRModule) -> bool:
    return any(_has_reduction(func) for func in mod.functions.values() if isinstance(func, tirx.PrimFunc))


def reduction_flags(mod: tvm.IRModule) -> tuple[bool, tuple[bool, ...]]:
    """Scan each PrimFunc once for the module and per-output reduction flags.

    An unrelated injective output must not inherit a reduction's looser
    tolerance merely because both appear in the same graph result tuple.
    """
    reductions = {gv: _has_reduction(func) for gv, func in mod.functions.items() if isinstance(func, tirx.PrimFunc)}
    env = {param: False for param in mod["main"].params}

    def evaluate(expr):
        if isinstance(expr, relax.Var):
            return env[expr]
        if isinstance(expr, relax.Tuple):
            return tuple(evaluate(field) for field in expr.fields)
        if isinstance(expr, relax.TupleGetItem):
            return evaluate(expr.tuple_value)[expr.index]
        if isinstance(expr, relax.SeqExpr):
            for block in expr.blocks:
                for binding in block.bindings:
                    env[binding.var] = evaluate(binding.value)
            return evaluate(expr.body)
        if storage_op(expr) is not None:
            return evaluate(expr.args[1])
        if isinstance(expr, relax.Call) and isinstance(expr.op, tvm.ir.Op) and expr.op.name == "relax.call_tir":
            dependencies = _pytree.tree_leaves(evaluate(expr.args[1]))
            reduced = reductions.get(expr.args[0], False) or any(dependencies)
            info = expr.struct_info
            return tuple(reduced for _ in info.fields) if isinstance(info, relax.TupleStructInfo) else reduced
        return False

    return any(reductions.values()), tuple(_pytree.tree_leaves(evaluate(mod["main"].body)))


def output_reduction_flags(mod: tvm.IRModule) -> tuple[bool, ...]:
    return reduction_flags(mod)[1]


def _snapshot(value):
    return _pytree.tree_map(lambda leaf: leaf.detach().clone() if isinstance(leaf, torch.Tensor) else leaf, value)


def _storage_groups(inputs, outputs):
    """Give tensors sharing storage the same index, including graph inputs."""
    storages = {}
    return tuple(storages.setdefault(value.untyped_storage(), len(storages))
                 for value in _pytree.tree_leaves((inputs, outputs)) if isinstance(value, torch.Tensor))


def _assert_outputs_close(actual, expected, *, reduction: bool = False, output_reductions=None, expected_layouts=None):
    actual_leaves, actual_spec = _pytree.tree_flatten(actual)
    expected_leaves, expected_spec = _pytree.tree_flatten(expected)
    if actual_spec != expected_spec:
        raise GraphValidationError(f"Compiled graph changed its output structure: {actual_spec} != {expected_spec}")
    if output_reductions is not None and len(output_reductions) != len(actual_leaves):
        raise GraphValidationError("Compiled graph has inconsistent output validation metadata")
    for index, (value, reference) in enumerate(zip(actual_leaves, expected_leaves)):
        if isinstance(reference, torch.Tensor):
            if not isinstance(value, torch.Tensor):
                raise GraphValidationError(f"Output {index} is not a Tensor")
            if expected_layouts is not None and (value.stride(), value.storage_offset()) != expected_layouts[index]:
                raise GraphValidationError(f"Compiled graph changed the strides or storage offset of output {index}")
            reduced = bool(output_reductions[index]) if output_reductions is not None else reduction
            tolerances = {
                torch.float32: (1e-4, 1e-4 if reduced else 1e-5),
                torch.float16: (1e-2, 1e-2) if reduced else (1e-3, 1e-3),
                torch.bfloat16: (2e-2, 2e-2) if reduced else (1e-2, 1e-2),
            }
            rtol, atol = tolerances.get(reference.dtype, (0, 0))
            try:
                torch.testing.assert_close(value, reference, rtol=rtol, atol=atol, equal_nan=True)
            except AssertionError as error:
                raise GraphValidationError(f"Compiled graph output {index} failed correctness validation: {error}") from error
            if reference.is_floating_point():
                zero = (value == 0) & (reference == 0)
                if not torch.equal(torch.signbit(value)[zero], torch.signbit(reference)[zero]):
                    raise GraphValidationError(f"Compiled graph output {index} changed the sign of zero")
        elif type(value) is not type(reference) or value != reference:
            raise GraphValidationError(f"Compiled graph changed scalar output {index}: {value!r} != {reference!r}")


def validate_runner(runner: Callable, reference: Callable, inputs: Sequence[Any]) -> None:
    """Check output values, layout and storage aliasing on real inputs.

    Runtime/device errors intentionally escape. Only numerical or output-contract
    mismatches become GraphValidationError. Only optional candidates may be discarded.
    """
    with torch.no_grad():
        # Run guarded plans first so invalid initial indices raise before
        # launching the eager device implementation, even for intermediates.
        guarded = getattr(runner, "has_runtime_guards", False)
        if guarded:
            actual = runner(*inputs)
        expected = reference(*inputs)
        # Even a plan with no view instructions can accidentally expose an
        # input or reuse an output. Cloning loses those aliases and may also
        # normalize strides and offsets, so capture both contracts first.
        aliases = _storage_groups(inputs, expected)
        layouts = [(v.stride(), v.storage_offset()) if isinstance(v, torch.Tensor) else None
                   for v in _pytree.tree_leaves(expected)]
        expected = _snapshot(expected)
        if not guarded:
            actual = runner(*inputs)
        _assert_outputs_close(
            actual,
            expected,
            reduction=bool(getattr(runner, "has_reduction", False)),
            output_reductions=getattr(runner, "output_reductions", None),
            expected_layouts=layouts,
        )
        if _storage_groups(inputs, actual) != aliases:
            raise GraphValidationError("Compiled graph changed output storage aliasing")


@dataclass(frozen=True)
class FusionDecision:
    accepted: bool
    reason: str
    baseline_device_ms: tuple[float, ...] = ()
    candidate_device_ms: tuple[float, ...] = ()

    @property
    def speedup(self) -> float | None:
        if not self.baseline_device_ms or not self.candidate_device_ms:
            return None
        return statistics.median(self.baseline_device_ms) / statistics.median(self.candidate_device_ms)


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


def timing_is_unstable(samples):
    """Use the same relative spread for pilot measurements and debug reports."""
    return max(samples) - min(samples) > TIMING_TOLERANCE * statistics.median(samples)


def _clear_win(samples, *, native=False):
    """End a pilot only if the same plan clearly beats every rival in every round."""
    if native:
        # Absolute times may drift together. Only the first round's winner
        # can win all paired rounds, whether Torch or a compiled schedule.
        winner = min(range(len(samples)), key=lambda i: samples[i][0])
    else:
        # Only a stable win by the cached schedule can bypass a fresh search.
        if any(timing_is_unstable(s) for s in samples):
            return False
        winner = len(samples) - 1
    return all(
        1 - trial / base > MIN_SPEEDUP + TIMING_TOLERANCE
        for i, series in enumerate(samples) if i != winner
        for base, trial in zip(series, samples[winner], strict=True)
    )


def _kernel_decision(base, candidate, *, same_graph=False, min_speedup=MIN_SPEEDUP, aggregate=statistics.median):
    if (len(base) != len(candidate) or len(base) < MEASUREMENT_ROUNDS
            or any(not math.isfinite(t) or t <= 0 for t in (*base, *candidate))):
        return FusionDecision(False, "missing or invalid kernel samples")
    evidence = dict(baseline_device_ms=base, candidate_device_ms=candidate)
    gains = [1 - new / old for old, new in zip(base, candidate)]
    # Use paired improvements: common clock drift can move both absolute
    # times without changing their relative benefit.
    if min(gains) <= 0:
        return FusionDecision(False, "kernel speedup is not repeatable", **evidence)
    # Replacing a launch preserves the graph and its ABI. Other unchanged
    # kernels dilute the gain, so require it to beat noise in every round.
    if same_graph:
        if min(gains) <= TIMING_TOLERANCE:
            return FusionDecision(False, "schedule improvement within timing noise", **evidence)
    elif aggregate(gains) < min_speedup or min(gains) < min_speedup - TIMING_TOLERANCE:
        return FusionDecision(False, "paired kernel improvement below threshold", **evidence)
    return FusionDecision(True, "repeatable reduction in total NPU kernel time", **evidence)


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


class KernelComparison:
    """Resolve a validated first-stage candidate on the same trace as later trials."""

    def __init__(self, selected, candidate=None, retry_reason=None, *, fusion_failed=False):
        self.selected = selected
        self.candidate = candidate
        self.retry_reason = retry_reason
        self.fusion_failed = fusion_failed
        self.alternatives = []

    def add_schedules(self, pool, reference, args):
        """At most three challengers per graph, regardless of launch count."""
        for index, runner in enumerate((self.selected.runner, self.candidate)):
            if runner is None:
                continue
            alternative = _validated_schedule(pool, runner, reference, args)
            if alternative is None:
                continue
            self.alternatives.append((index, alternative))
            groups = pool.schedule_groups(runner)
            if len(groups) < 2:
                continue
            if len(groups) == 2:
                # Changing both launches can change their individual timings.
                # Measure the two independent substitutions directly.
                subsets = [{key} for key in groups]
            else:
                # For larger graphs use one short trace to propose a mix.
                # Only actual whole-graph measurements decide the winner.
                try:
                    pilot = self.selected.measure(
                        (runner, alternative), args, profiler.capture_kernel_plans, accept_short=lambda _: True,
                    )
                except MeasurementUnavailableError as error:
                    record("event", "schedule pilot", error=str(error))
                    continue
                choices = _preferred_kernels(groups, *pilot.launch_samples)
                subsets = [choices] if 0 < len(choices) < len(groups) else []
            for choices in subsets:
                mixed = _validated_schedule(pool, runner, reference, args, choices)
                if mixed is not None:
                    self.alternatives.append((index, mixed))
                    record("event", "mixed schedule", runner=mixed, changed=len(choices), groups=len(groups))

    def measure(self, trials, args, measure):
        runners = [self.selected.runner]
        if self.candidate is not None:
            runners.append(self.candidate)
        plans = [*runners, *(runner for _, runner in self.alternatives)]
        all_plans = [*plans, *trials]
        samples = self.selected.measure(all_plans, args, measure)
        record("samples", all_plans, samples)
        # All variants compete against the same starting plan. Comparing
        # against the last winner would compound the threshold at every step.
        times = list(samples[:len(runners)])
        for offset, (index, runner) in enumerate(self.alternatives, len(runners)):
            decision = _kernel_decision(samples[index], samples[offset], same_graph=True)
            record("event", "elementwise schedule", runner=runner, decision=decision)
            if decision.accepted and statistics.median(samples[offset]) < statistics.median(times[index]):
                runners[index], times[index] = runner, samples[offset]
        self.alternatives.clear()
        self.selected.runner = runners[0]
        base = times[0]
        if self.candidate is not None:
            self.candidate = runners[1]
            decision = _kernel_decision(base, times[1])
            if self.retry_reason:
                decision = replace(decision, reason=f"Linear + ReLU retry: {decision.reason} (full fusion failed: {self.retry_reason})")
            record("event", "initial fusion", runner=self.candidate, decision=decision)
            self.selected.fusion_decision = decision
            if decision.accepted:
                base = times[1]
                self.selected.runner = self.candidate
            self.candidate = None
        return base, *samples[len(plans):]

    def finish(self, args):
        """No horizontal trial reached measurement. Resolve the first stage alone."""
        if self.candidate is not None or self.alternatives:
            try:
                self.measure([], args, profiler.measure_kernel_plans)
            except MeasurementUnavailableError as error:
                self.selected.fusion_decision = FusionDecision(False, f"measurement unavailable: {error}")
                self.candidate = None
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
    plans = [selected.runner]
    if pool is not None:
        alternative = _validated_schedule(pool, selected.runner, reference, inputs)
        if alternative is not None:
            plans.append(alternative)
    plans.append(native)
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
        compiled_ms, torch_ms = capture.samples[0], capture.samples[-1]
        if len(plans) == 3:
            launch = _kernel_decision(compiled_ms, capture.samples[1], same_graph=True)
            record("event", "elementwise schedule", runner=plans[1], decision=launch)
            if launch.accepted:
                selected.runner, compiled_ms = plans[1], capture.samples[1]
        decision = _kernel_decision(torch_ms, compiled_ms, min_speedup=MIN_SPEEDUP_VS_TORCH, aggregate=statistics.fmean)
    selected.backend_decision = decision
    record("event", "Torch vs TileLang", runner=selected.runner, decision=decision, native_kernels=native.kernel_count)
    if decision.baseline_device_ms and not decision.accepted:
        selected.runner = native
