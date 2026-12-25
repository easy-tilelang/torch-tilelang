"""Evaluate FX rewrites against the best validated runner for a partition."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
import logging
from statistics import median

from torch import fx
from tvm import relax

from .debug import record
from .layout import compute_device
from .autotune import LoweredPlan, Schedule, VectorWidth, group_vector_width, group_width, schedule_module, tune
from .config import GraphConfig, _ScheduleConfig
from .horizontal import vector_core_budget
from .frontend import BAG_RULE, import_partition
from .fusion import KernelComparison, linear_relu_candidate, select_fusion
from .fx_ops import bmm_nt, paired_index_args
from .ops import normalization
from .runtime import KernelPool, build_runner
from .schedules.ascend.embedding_bag import bag_vector_width

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Rewrite:
    option: str
    applicable: Callable[[Sequence[fx.Node]], bool]
    attribute: str
    label: Callable[[int], str]
    horizontal: bool = False
    vector_width: VectorWidth | None = None


def _horizontal_rules(plan):
    return {rule.attribute: rule.vector_width for rule in plan if rule.horizontal}


def _has_indexed_dot(nodes):
    return any(
        n.target is bmm_nt and len(n.users) == 1 and paired_index_args(next(iter(n.users))) is not None
        for n in nodes
    )


REWRITES = (
    Rewrite("fuse_bags", BAG_RULE.applicable, "tl.bag_group", lambda size: f"grouped_embedding_bag({size})",
            horizontal=True, vector_width=bag_vector_width),
    Rewrite("fuse_gather", _has_indexed_dot, "tl.indexed_dot", lambda _: "indexed_dot"),
    Rewrite("fuse_normalization", normalization.applicable, normalization.MARKER,
            lambda steps: f"alternating_normalization({steps})"),
)


def _applied(mod, rules):
    """Count live calls, including repeated uses of one deduplicated PrimFunc."""
    labels = []

    def visit(expr):
        if not isinstance(expr, relax.Call) or getattr(expr.op, "name", None) != "relax.call_tir":
            return
        attrs = mod[expr.args[0]].attrs
        if attrs is not None:
            for rule in rules:
                value = attrs.get(rule.attribute)
                if value:
                    labels.append(rule.label(int(value)))

    relax.analysis.post_order_visit(mod["main"].body, visit)
    return tuple(labels)


def _rewrite_graph(original):
    # Partitioning may interleave placeholders with consumers. Moving only
    # placeholders preserves the order of all computations and graph inputs.
    graph = deepcopy(original.graph)
    first = next(n for n in graph.nodes if n.op != "placeholder")
    for node in list(graph.nodes):
        if node.op == "placeholder":
            first.prepend(node)
    return fx.GraphModule(original, graph)


def _compile_plan(original, args, config, plan, *, schedule=None, pool=None):
    options = {rule.option: True for rule in plan}
    horizontal = _horizontal_rules(plan)
    if horizontal:
        cores = vector_core_budget(compute_device(args), _ScheduleConfig.num_cores)
        options["horizontal_capacity"] = schedule.width if schedule else cores

    mod = import_partition(_rewrite_graph(original), args, **options)
    targeted = linear_relu_candidate(mod)
    if targeted is not None:
        mod = targeted
    labels = _applied(mod, plan)
    if not labels:
        return None, ()
    if schedule is not None:
        mod = schedule_module(mod, horizontal, schedule)
    elif horizontal and (width := group_width(mod, horizontal)):
        # The tuner owns both regular search and recovery from resource limits.
        lanes = group_vector_width(mod, horizontal, _ScheduleConfig.vector_width)
        budget = Schedule(width, cores, _ScheduleConfig.threads, lanes)
        if cores < _ScheduleConfig.num_cores:
            mod = schedule_module(mod, horizontal, budget)
        return LoweredPlan(mod, config, budget), labels
    return build_runner(mod, config, kernel_pool=pool), labels


def profile_rewrites(original, selected, args, config: GraphConfig, *, reference=None, rules=REWRITES, pool=None, comparison=None):
    reference = original if reference is None else reference
    nodes = tuple(original.graph.nodes)
    active = tuple(rule for rule in rules if rule.applicable(nodes))
    if not active:
        return comparison.finish(args) if comparison else selected
    # Try composition first. If it fails, a single rewrite can still win.
    plans = [active]
    if len(active) > 1:
        plans.extend((rule,) for rule in active)
    attempts = []
    pool = pool or KernelPool()
    for plan in plans:
        horizontal = _horizontal_rules(plan)
        try:
            candidate, labels = _compile_plan(original, args, config, plan, pool=pool)
            if candidate is None:
                record("event", "rewrite", rules=[r.option for r in plan], result="no applicable lowering")
                continue
        except Exception as error:
            logger.debug("Rewrite compilation failed", exc_info=True)
            name = "+".join(rule.option for rule in plan)
            record("event", "rewrite", rules=name, error=str(error))
            attempts.append(f"{name} compilation failed: {error}")
            continue

        # Never catch device execution errors as candidate compilation failures.
        if isinstance(candidate, LoweredPlan):
            def compile_variant(schedule):
                if schedule.width != candidate.default.width:
                    return _compile_plan(original, args, config, plan, schedule=schedule, pool=pool)
                mod = candidate.mod
                if schedule != candidate.default:
                    # Grid and thread changes leave the legalized graph intact.
                    mod = schedule_module(mod, horizontal, schedule)
                return build_runner(mod, config, kernel_pool=pool), labels

            stage = comparison or KernelComparison(selected)
            result, applied = tune(candidate, stage, args, reference, compile_variant, pool=pool)
            labels = applied or labels
            selected = stage.finish(args)
            comparison = None
        else:
            if comparison:
                selected = comparison.finish(args)
                comparison = None
            result = select_fusion(selected.runner, candidate, args, reference=reference)
        selected.measurement_pending |= result.measurement_pending
        label = " + ".join(labels)
        decision = result.fusion_decision
        record("event", "rewrite", rules=[r.option for r in plan], applied=labels, decision=decision)
        if decision.accepted:
            selected.runner = result.runner
            selected.fusion_decision = replace(decision, reason=f"{label}: {decision.reason}")
            if len(plan) == len(active):
                break
        else:
            attempts.append(f"{label} rejected: {decision.reason}")
    if comparison:
        selected = comparison.finish(args)
    if pool.hits or pool.misses:
        attempts.append(f"kernel reuse {pool.hits}, compiler calls {pool.misses}")
    if attempts:
        decision = selected.fusion_decision
        selected.fusion_decision = replace(decision, reason=", ".join([decision.reason, *attempts]))
    return selected


def profile_concat(selected, args, *, reference, pool):
    """Test one direct-write plan without reselecting unaffected kernels."""
    from .concat_fusion import make_concat_candidate
    from .runtime import TorchGraphRunner

    previous = selected.runner
    if not isinstance(previous, TorchGraphRunner) or previous.kernel_count < 2:
        return selected

    prior = selected.fusion_decision
    notes = []
    try:
        mod = make_concat_candidate(previous.mod, previous.config, notes=notes)
        if mod is None:
            if notes:
                selected.fusion_decision = replace(prior, reason=", ".join([prior.reason, *notes]))
                record("event", "rewrite", rules=["producer_concat"], decision=selected.fusion_decision)
            return selected
        with pool.batch():
            candidate = TorchGraphRunner(mod, previous.config, pool=pool, reuse=previous)
    except Exception as error:
        logger.debug("Producer + concat candidate compilation failed", exc_info=True)
        detail = f"{type(error).__name__}: {error}"
        record("event", "rewrite", rules=["producer_concat"], error=detail)
        reason = ", ".join([prior.reason, *notes, f"producer_concat compilation failed: {detail}"])
        selected.fusion_decision = replace(prior, reason=reason)
        return selected

    result = select_fusion(previous, candidate, args, reference=reference)
    selected.measurement_pending |= result.measurement_pending
    decision = result.fusion_decision
    record("event", "rewrite", rules=["producer_concat"], applied=["producer_concat"], decision=decision)
    if decision.accepted:
        selected.runner = result.runner
        history = [prior.reason] if prior.accepted else []
        reason = ", ".join([f"producer_concat: {decision.reason}", *notes, *history])
        selected.fusion_decision = replace(decision, reason=reason)
        return selected

    reason = ", ".join([prior.reason, *notes, f"producer_concat rejected: {decision.reason}"])
    # Keep the earlier comparison's samples and speedup together. If there
    # was no measured comparison, expose this trial's samples directly.
    if prior.accepted or prior.baseline_device_ms:
        if decision.candidate_device_ms:
            base = median(decision.baseline_device_ms) * 1000
            trial = median(decision.candidate_device_ms) * 1000
            reason += f" (median baseline {base:.3f}us, candidate {trial:.3f}us)"
        decision = prior
    selected.fusion_decision = replace(decision, reason=reason)
    return selected
