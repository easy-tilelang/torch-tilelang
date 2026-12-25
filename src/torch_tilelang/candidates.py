"""Evaluate FX rewrites against the best validated runner for a partition."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
import logging

from torch import fx
from tvm import relax

from .debug import record
from .layout import compute_device
from .autotune import LoweredPlan, Schedule, VectorWidth, group_vector_width, group_width, schedule_module, tune
from .config import GraphConfig, _ScheduleConfig
from .horizontal import vector_core_budget
from .frontend import import_partition
from .lowering.rewrites import BAG_RULE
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


def _compile_plan(original, args, config, plan, *, schedule=None, pool=None):
    options = {rule.option: True for rule in plan}
    horizontal = _horizontal_rules(plan)
    if horizontal:
        cores = vector_core_budget(compute_device(args), _ScheduleConfig.num_cores)
        options["horizontal_capacity"] = schedule.width if schedule else cores

    mod = import_partition(original, args, **options)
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


def _build_variant(candidate, labels, horizontal, pool, compile_plan, schedule):
    # Group width changes dataflow. Grid and thread changes only annotate TIR.
    if schedule.width != candidate.default.width:
        return compile_plan(schedule=schedule)
    mod = candidate.mod if schedule == candidate.default else schedule_module(candidate.mod, horizontal, schedule)
    return build_runner(mod, candidate.config, kernel_pool=pool), labels


def profile_rewrites(original, selected, args, config: GraphConfig, *, reference=None, rules=REWRITES, pool=None, comparison=None):
    """Test the composition first, then individual changes against the best plan."""
    reference = original if reference is None else reference
    comparison = comparison or KernelComparison(selected)
    nodes = tuple(original.graph.nodes)
    active = tuple(rule for rule in rules if rule.applicable(nodes))
    if not active:
        return comparison.finish(args)
    plans = [active]
    if len(active) > 1:
        plans.extend((rule,) for rule in active)
    attempts = []
    pool = pool or KernelPool()
    for plan in plans:
        compile_plan = partial(_compile_plan, original, args, config, plan, pool=pool)
        try:
            candidate, labels = compile_plan()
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
            compile_variant = partial(_build_variant, candidate, labels, _horizontal_rules(plan), pool, compile_plan)
            result, applied = tune(candidate, comparison, args, reference, compile_variant, pool=pool)
            labels = applied or labels
            selected = comparison.finish(args)
        else:
            selected = comparison.finish(args)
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
    selected = comparison.finish(args)
    if pool.hits or pool.misses:
        attempts.append(f"kernel reuse {pool.hits}, compiler calls {pool.misses}")
    if attempts:
        decision = selected.fusion_decision
        selected.fusion_decision = replace(decision, reason=", ".join([decision.reason, *attempts]))
    return selected
