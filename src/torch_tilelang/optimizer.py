"""Prepare one static partition, keeping device execution outside compilation retries."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import NamedTuple

from tilelang import tvm

from . import candidates, fusion
from .compile_stats import phase
from .debug import record, report_timing
from .errors import UnsupportedGraphError, UnsupportedScheduleError
from .frontend import import_partition
from .fx_ops import UnsupportedMatmulMode
from .fx_reference import can_profile_reference
from .layout import compute_device
from .runtime import KernelPool, build_runner
from .scoring import FusionDecision
from .validation import GraphValidationError, validate_runner


class PreparedPartition(NamedTuple):
    runner: Callable
    fallback_reason: str | None = None
    matmul_mode: str | None = None


def _fusion_runners(mod, config, pool):
    """Build the full grouping or independently try narrower legal groupings."""
    def build(graph):
        return build_runner(graph, config, kernel_pool=pool)

    grouped = None
    try:
        grouped = fusion.group_operations(mod)
        if grouped is mod:
            return []
        return [(build(fusion.lower_groups(mod, grouped)), None)]
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
        record("event", "FuseOps + FuseTIR", error=failure)
        retries = [("Linear + ReLU", partial(fusion.linear_relu_candidate, mod))]
        if isinstance(error, UnsupportedScheduleError) and grouped is not None:
            retries.append(("Partial fusion", partial(fusion.partial_fusion_candidate, mod, grouped, error.symbols)))

        runners = []
        for label, rewrite in retries:
            try:
                graph = rewrite()
                if graph is None or any(tvm.ir.structural_equal(graph, runner.mod) for runner, _ in runners):
                    continue
                runners.append((build(graph), f"{label} retry (full fusion failed: {failure})"))
            except Exception as retry_error:
                record("event", label, error=f"{type(retry_error).__name__}: {retry_error}")
        if not runners:
            raise
        return runners


def _initial_comparison(baseline, config, pool, reference, args):
    selected = fusion.SelectedRunner(baseline, FusionDecision(False, "no fusion groups"))
    comparison = fusion.KernelComparison(selected)
    if baseline.kernel_count < 2:
        selected.fusion_decision = FusionDecision(False, "no kernels to combine")
        return comparison

    try:
        runners = _fusion_runners(baseline.mod, config, pool)
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
        selected.fusion_decision = FusionDecision(False, f"candidate compilation failed: {failure}")
        record("event", "initial fusion", decision=selected.fusion_decision)
        return comparison

    for candidate, retry in runners:
        try:
            validate_runner(candidate, reference, args)
        except GraphValidationError as error:
            selected.fusion_decision = FusionDecision(False, str(error))
            record("event", "initial fusion", runner=candidate, decision=selected.fusion_decision)
        else:
            comparison.fusions.append((candidate, retry))
    return comparison


def optimize(original, baseline, reference, args, config, pool, device):
    """Compare complete plans. A single launch can still have a better schedule."""
    native = config.compare_native and device.type == "npu" and can_profile_reference(args)
    joint = native and baseline.kernel_count == 1
    with phase("initial fusion", pool):
        comparison = _initial_comparison(baseline, config, pool, reference, args)
    if not joint:
        with phase("schedule alternatives", pool):
            comparison.add_schedules(pool, reference, args)
    with phase("rewrites", pool):
        selected = candidates.profile_rewrites(original, comparison.selected, args, config, reference=reference,
                                               pool=pool, comparison=comparison)
    if native:
        fusion.compare_native(selected, reference, args, device, pool=pool if joint and selected.runner is baseline else None)
    return selected


def prepare_partition(original, reference, args, config, *, debug=False):
    """Only capability rejection permits fallback to the original FX operations."""
    try:
        with phase("import"):
            mod = import_partition(original, args, require_npu=True)
    except UnsupportedGraphError as error:
        mode = error.mode if isinstance(error, UnsupportedMatmulMode) else None
        return PreparedPartition(reference.forward, str(error), mode)

    device = compute_device(args)
    pool = KernelPool(device)
    with phase("baseline", pool):
        baseline = build_runner(mod, config, kernel_pool=pool)
    try:
        baseline.check_context(args, device)
    except UnsupportedGraphError as error:
        return PreparedPartition(reference.forward, str(error))
    validate_runner(baseline, reference, args)
    record("event", "baseline", runner=baseline, validation="passed", kernels=baseline.kernel_count)
    mode = "FP32" if baseline.requires_fp32_matmul else None
    if not baseline.kernel_count:
        return PreparedPartition(baseline, matmul_mode=mode)

    selected = optimize(original, baseline, reference, args, config, pool, device)
    if debug:
        report_timing(baseline, getattr(selected, "runner", selected), args)
    return PreparedPartition(selected, matmul_mode=mode)
