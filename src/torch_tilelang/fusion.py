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

from .diagnostics import record
from .compat.profiler import measure as _measure
from .compat.profiler import measure_kernel_pair
from .errors import MeasurementUnavailableError
from .layout import is_reshape_view_call, is_transpose_view_call


class GraphValidationError(RuntimeError):
    """A compiled graph disagrees with its Torch reference."""


def make_fusion_candidate(mod: tvm.IRModule) -> tvm.IRModule:
    """Group pure call_tir producers before target scheduling.

    This deliberately uses the TVM revision shipped with TileLang instead of
    importing the reference PR's copied FuseTIR or scheduled-block canonicalizer.
    VF regions do not exist yet, so this pass cannot flatten their boundaries.
    Unsupported fused groups are rejected by target scheduling and the caller
    retains its independently compiled baseline.
    """
    grouped = tvm.transform.Sequential([relax.transform.AnnotateTIROpPattern(), relax.transform.FuseOps()])(mod)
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


def has_reduction(mod: tvm.IRModule) -> bool:
    found = False

    def visit(node):
        nonlocal found
        if isinstance(node, tirx.SBlock) and any(iv.iter_type == tirx.IterVar.CommReduce for iv in node.iter_vars):
            found = True

    for func in mod.functions.values():
        if isinstance(func, tirx.PrimFunc):
            tirx.stmt_functor.post_order_visit(func.body, visit)
    return found


def output_reduction_flags(mod: tvm.IRModule) -> tuple[bool, ...]:
    """Track reduction dependence per output, not per graph.

    An unrelated injective output must not inherit a reduction's looser
    tolerance merely because both appear in the same graph result tuple.
    """
    reductions = {gv: has_reduction(tvm.IRModule({gv: func})) for gv, func in mod.functions.items() if isinstance(func, tirx.PrimFunc)}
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
        if is_transpose_view_call(expr) or is_reshape_view_call(expr):
            return evaluate(expr.args[1])
        if isinstance(expr, relax.Call) and isinstance(expr.op, tvm.ir.Op) and expr.op.name == "relax.call_tir":
            dependencies, _ = _pytree.tree_flatten(evaluate(expr.args[1]))
            reduced = reductions.get(expr.args[0], False) or any(dependencies)
            info = expr.struct_info
            return tuple(reduced for _ in info.fields) if isinstance(info, relax.TupleStructInfo) else reduced
        return False

    flags, _ = _pytree.tree_flatten(evaluate(mod["main"].body))
    return tuple(flags)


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


def validate_runner(runner: Callable, reference: Callable, inputs: Sequence[Any], *, config=None, check_aliases: bool = True) -> None:
    """Check a pure inference runner on real inputs, before accepting it.

    Runtime/device errors intentionally escape. Only numerical or output-contract
    mismatches become GraphValidationError, which permits a safe eager fallback.
    The legacy check_aliases keyword is accepted for compatibility. Output
    storage and layout are always checked, even when a caller passes False.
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
    baseline_wall_ms: tuple[float, ...] = ()
    candidate_wall_ms: tuple[float, ...] = ()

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

    def __call__(self, *args):
        return self.runner(*args)

    def __getattr__(self, name):
        return getattr(self.runner, name)


def _kernel_decision(base, candidate, config):
    evidence = dict(baseline_device_ms=base, candidate_device_ms=candidate)
    gains = [1 - new / old for old, new in zip(base, candidate)]
    # Use paired improvements: common clock drift can move both absolute
    # times without changing their relative benefit.
    if min(gains) <= 0:
        return FusionDecision(False, "kernel speedup is not repeatable", **evidence)
    if statistics.median(gains) < config.min_speedup or min(gains) < config.min_speedup - config.max_regression:
        return FusionDecision(False, "paired kernel improvement below threshold", **evidence)
    return FusionDecision(True, "repeatable reduction in total NPU kernel time", **evidence)


def _device_wall_decision(evidence, config):
    """Apply the event/msprof policy after validating all paired samples."""
    baseline_device = evidence["baseline_device_ms"]
    candidate_device = evidence["candidate_device_ms"]
    baseline_wall = evidence["baseline_wall_ms"]
    candidate_wall = evidence["candidate_wall_ms"]
    # A noisy median must not override inconsistent paired results.
    if any(candidate >= base for base, candidate in zip(baseline_device, candidate_device)):
        return FusionDecision(False, "device speedup is not repeatable", **evidence)
    limit = getattr(config, "max_regression", 0.02)
    # With noisy device or wall samples, require separation even across rounds.
    conservative = any(
        (max(samples) - min(samples)) / statistics.median(samples) > limit
        for samples in evidence.values()
    )
    base_time = min(baseline_device) if conservative else statistics.median(baseline_device)
    candidate_time = max(candidate_device) if conservative else statistics.median(candidate_device)
    if candidate_time > base_time * (1 - getattr(config, "min_speedup", 0.05)):
        reason = ("conservative device improvement is below the configured threshold" if conservative
                  else "device improvement is below the configured threshold")
        return FusionDecision(False, reason, **evidence)
    if statistics.median(candidate_wall) > statistics.median(baseline_wall) * (1 + limit):
        return FusionDecision(False, "end-to-end graph regression", **evidence)
    reason = ("correct with conservative device improvement despite timing variability" if conservative
              else "correct with repeatable device and graph timing")
    return FusionDecision(True, reason, **evidence)


class KernelComparison:
    """Resolve a validated first-stage candidate on the same trace as later trials."""

    def __init__(self, selected, candidate=None, retry_reason=None):
        self.selected = selected
        self.candidate = candidate
        self.retry_reason = retry_reason

    def measure(self, trials, args, config, measure):
        runners = [self.selected.runner]
        if self.candidate is not None:
            runners.append(self.candidate)
        with torch.no_grad():
            samples = measure([*runners, *trials], args, args[0].device, config.benchmark_repeats)
        base = samples[0]
        if self.candidate is not None:
            decision = _kernel_decision(base, samples[1], config)
            if self.retry_reason:
                decision = replace(decision, reason=f"Linear + ReLU retry: {decision.reason} (full fusion failed: {self.retry_reason})")
            record("event", "initial fusion", runner=self.candidate, decision=decision)
            if decision.accepted:
                base = samples[1]
                self.selected = SelectedRunner(self.candidate, decision)
            else:
                self.selected.fusion_decision = decision
            self.candidate = None
        return base, *samples[len(runners):]

    def finish(self, args, config):
        """No horizontal trial reached measurement. Resolve the first stage alone."""
        if self.candidate is not None:
            from .compat.profiler import measure_kernel_plans

            try:
                self.measure([], args, config, measure_kernel_plans)
            except MeasurementUnavailableError as error:
                self.selected.fusion_decision = FusionDecision(False, f"measurement unavailable: {error}")
                self.candidate = None
        return self.selected


def select_fusion(
    baseline: Callable,
    candidate: Callable,
    example_inputs: Sequence[Any],
    config,
    *,
    reference: Callable | None = None,
    benchmark: Callable | None = None,
) -> SelectedRunner:
    """Require numerical validity and repeatable speedup on the configured metric.

    Alternate execution order to reduce drift. Empty/non-finite measurements
    never imply a win. A caller supplying a benchmark must propagate device
    failures; returning None represents unavailable measurement.
    """
    reference = baseline if reference is None else reference
    validate_runner(baseline, reference, example_inputs, config=config)
    try:
        validate_runner(candidate, reference, example_inputs, config=config)
    except GraphValidationError as error:
        return SelectedRunner(baseline, FusionDecision(False, str(error)))

    tensor_inputs = [value for value in example_inputs if isinstance(value, torch.Tensor)]
    if not tensor_inputs:
        return SelectedRunner(baseline, FusionDecision(False, "no tensor device for measurement"))
    device = tensor_inputs[0].device
    if benchmark is None and device.type != "npu":
        return SelectedRunner(baseline, FusionDecision(False, "NPU measurement unavailable"))
    repeats = getattr(config, "benchmark_repeats", 3)
    if repeats < 3:
        raise ValueError("Fusion selection requires at least three complete measurement rounds")
    backend = getattr(config, "benchmark_backend", "event")
    if backend == "kernel" and benchmark is None:
        try:
            with torch.no_grad():
                base, fused = measure_kernel_pair(baseline, candidate, example_inputs, device, repeats)
        except MeasurementUnavailableError as error:
            return SelectedRunner(baseline, FusionDecision(False, f"measurement unavailable: {error}"))
        decision = _kernel_decision(base, fused, config)
        return SelectedRunner(candidate if decision.accepted else baseline, decision)
    benchmark = _measure if benchmark is None else benchmark
    if backend not in ("kernel", "event", "msprof"):
        raise ValueError("Fusion timing requires kernel, event or msprof")
    metrics = (("device", backend),) if backend == "kernel" else (("device", backend), ("wall", "wall"))
    values = {"baseline_device_ms": [], "candidate_device_ms": [], "baseline_wall_ms": [], "candidate_wall_ms": []}
    with torch.no_grad():
        for round_index in range(repeats):
            order = (("baseline", baseline), ("candidate", candidate))
            if round_index % 2:
                order = tuple(reversed(order))
            for name, runner in order:
                for boundary, method in metrics:
                    try:
                        value = benchmark(runner, example_inputs, device, method)
                    except MeasurementUnavailableError as error:
                        return SelectedRunner(baseline, FusionDecision(False, f"measurement unavailable: {error}"))
                    if value is None or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                        return SelectedRunner(baseline, FusionDecision(False, "invalid or missing timing sample"))
                    values[f"{name}_{boundary}_ms"].append(float(value))
    evidence = {key: tuple(samples) for key, samples in values.items()}
    if backend == "kernel":
        decision = _kernel_decision(evidence["baseline_device_ms"], evidence["candidate_device_ms"], config)
    else:
        decision = _device_wall_decision(evidence, config)
    return SelectedRunner(candidate if decision.accepted else baseline, decision)
