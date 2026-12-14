"""Evaluate FX rewrites against the best validated runner for a partition."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
import logging

from torch import fx
from tvm import relax

from .diagnostics import record
from .autotune import LoweredPlan, Schedule, VectorWidth, group_vector_width, group_width, schedule_module, tune
from .config import GraphConfig
from .horizontal import vector_core_budget
from .frontend import BAG_RULE, fx_to_relax
from .fusion import KernelComparison, linear_relu_candidate, select_fusion
from .fx_ops import bmm_nt, paired_index_args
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


def _compile_plan(original, args, config, plan, attempts, *, schedule=None, pool=None, defer=False):
    options = {rule.option: True for rule in plan}
    horizontal = _horizontal_rules(plan)
    if horizontal:
        configured = getattr(config, "num_cores", GraphConfig.num_cores)
        cores = vector_core_budget(args[0].device, configured)
        options["horizontal_capacity"] = schedule.width if schedule else cores

    while True:
        gm = _rewrite_graph(original)
        mod = fx_to_relax(gm, args, matrix_matmul_only=True, **options)
        targeted = linear_relu_candidate(mod)
        if targeted is not None:
            mod = targeted
        labels = _applied(mod, plan)
        if not labels:
            return None, ()
        if horizontal and schedule is None and cores < configured:
            # Keep unrelated kernels on the original partition configuration.
            budget = Schedule(group_width(mod, horizontal), cores, config.threads)
            mod = schedule_module(mod, horizontal, budget)
        if defer and group_width(mod, horizontal):
            return LoweredPlan(mod, config), labels
        if schedule is not None:
            return build_runner(schedule_module(mod, horizontal, schedule), config, kernel_pool=pool), labels
        try:
            return build_runner(mod, config, kernel_pool=pool), labels
        except Exception as error:
            # Only retry compilation. No candidate has been launched here.
            if not horizontal:
                raise
            width = group_width(mod, horizontal)
            if width <= 2 or width > options["horizontal_capacity"]:
                raise
            smaller = (width + 1) // 2
            attempts.append(f"horizontal width {width} compilation failed: {error}, retry width {smaller}")
            options["horizontal_capacity"] = smaller


def profile_rewrites(original, selected, args, config, *, reference=None, rules=REWRITES, pool=None, comparison=None):
    reference = original if reference is None else reference
    nodes = tuple(original.graph.nodes)
    active = tuple(rule for rule in rules if rule.applicable(nodes))
    if not active:
        return comparison.finish(args, config) if comparison else selected
    # Try composition first. If it fails, a single rewrite can still win.
    plans = [active]
    if len(active) > 1:
        plans.extend((rule,) for rule in active)
    attempts = []
    pool = pool or KernelPool()
    for plan in plans:
        horizontal = _horizontal_rules(plan)
        enabled = (horizontal and config is not None and config.horizontal_autotune
                   and config.benchmark_backend == "kernel" and args[0].device.type == "npu")
        try:
            candidate, labels = _compile_plan(original, args, config, plan, attempts, pool=pool, defer=enabled)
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
            width = group_width(candidate.mod, horizontal)
            cores = vector_core_budget(args[0].device, candidate.config.num_cores)
            lanes = group_vector_width(candidate.mod, horizontal, candidate.config.vector_width)
            default = Schedule(width, cores, candidate.config.threads, lanes)

            def compile_variant(schedule):
                if schedule == default:
                    return build_runner(candidate.mod, candidate.config, kernel_pool=pool), labels
                if schedule.width == default.width:
                    # Grid and thread changes leave the legalized graph intact.
                    mod = schedule_module(candidate.mod, horizontal, schedule)
                    return build_runner(mod, candidate.config, kernel_pool=pool), labels
                return _compile_plan(original, args, config, plan, attempts, schedule=schedule, pool=pool)

            stage = comparison or KernelComparison(selected)
            result, labels = tune(selected.runner, candidate, labels, args, config, reference, default, compile_variant, comparison=stage)
            selected = stage.finish(args, config)
            comparison = None
        else:
            if comparison:
                selected = comparison.finish(args, config)
                comparison = None
            result = select_fusion(selected.runner, candidate, args, config, reference=reference)
        label = " + ".join(labels)
        decision = result.fusion_decision
        record("event", "rewrite", rules=[r.option for r in plan], applied=labels, decision=decision)
        if decision.accepted:
            result.fusion_decision = replace(decision, reason=f"{label}: {decision.reason}")
            selected = result
            if len(plan) == len(active):
                break
        else:
            attempts.append(f"{label} rejected: {decision.reason}")
    if comparison:
        selected = comparison.finish(args, config)
    if pool.hits or pool.misses:
        attempts.append(f"kernel reuse {pool.hits}, compiler calls {pool.misses}")
    if attempts:
        decision = selected.fusion_decision
        selected.fusion_decision = replace(decision, reason=", ".join([decision.reason, *attempts]))
    return selected
