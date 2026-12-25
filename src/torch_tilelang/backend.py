"""Dynamo entry point and orchestration of ordered FX partitions."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
import logging

from torch import fx
from torch._guards import CompileContext
from torch.fx._lazy_graph_module import _LazyGraphModule

from .compat import profiler
from .compat.tilelang import resolve_graph_context, resolved_config
from .config import GraphConfig
from .debug import DebugSession
from .frontend import _has_forward_hooks, validate_inputs
from .fx_graph import manual_graph_guard, normalize_graph
from .fx_ops import has_global_forward_hooks
from .ordered import NativeNodeReport, partition_in_order
from .partition import CompiledPartition, PartitionReport

logger = logging.getLogger(__name__)


@dataclass
class GraphReport:
    partitions: list[PartitionReport] = field(default_factory=list)
    fallback_reason: str | None = None
    native_nodes: list[NativeNodeReport] = field(default_factory=list)
    debug_report_path: str | None = None


def _original_callable(gm):
    # Only Dynamo's active callback supplies a synthetic root. Exported graphs
    # can retain a previous ID and must still run their module hooks.
    active = CompileContext.current_compile_id()
    if active is None or gm.meta.get("dynamo_compile_id") is not active:
        return gm
    _LazyGraphModule.force_recompile(gm)
    return gm.forward


def _partition(gm, example_inputs, config, target, report):
    if _has_forward_hooks(gm):
        report.fallback_reason = "Graph contains forward hooks"
        return None, None
    graph, inputs, sources = normalize_graph(gm, example_inputs)
    regions = partition_in_order(graph, inputs, validate_inputs, report, sources)
    if not regions:
        report.fallback_reason = "Graph has no supported Ascend partitions"
        return None, None

    for name, (nodes, targets) in regions.items():
        status = PartitionReport(name, target_backend=target, node_names=nodes, targets=targets)
        report.partitions.append(status)
        region = graph.get_submodule(name)
        graph.set_submodule(name, CompiledPartition(region, config, status, reference=sources.reference(region)))
    return graph, sources


def _compile_graph(gm, example_inputs, config, target, session):
    original = _original_callable(gm)
    report = GraphReport()
    graph, sources = _partition(gm, example_inputs, config, target, report)
    if session is not None:
        try:
            session.plan(report, graph, sources)
        except Exception:
            logger.warning("Cannot publish debug report", exc_info=True)

    guard = manual_graph_guard(gm) if graph is not None and original is gm else None
    tuning_scope = profiler.tuning_session if len(report.partitions) > 1 else nullcontext

    def run(*args):
        if graph is None:
            return original(*args)
        # Decide before any native effects or partition calls have run.
        report.fallback_reason = guard() if guard else ("Graph contains global forward hooks" if has_global_forward_hooks() else None)
        if report.fallback_reason:
            return original(*args)
        try:
            with tuning_scope():
                return graph(*args)
        finally:
            if session is not None:
                session.flush()

    run.graph_report = report
    return run


def make_backend(config: GraphConfig | None = None) -> Callable:
    """Create a Dynamo backend with an immutable compilation configuration."""
    def backend(gm: fx.GraphModule, example_inputs, **kwargs):
        options = kwargs.pop("options", None) or {}
        if kwargs:
            raise ValueError(f"Unsupported graph backend arguments: {sorted(kwargs)}")
        # Resolve environment defaults when Dynamo compiles each graph.
        local = GraphConfig(**options) if config is None else replace(config, **options)
        context = resolve_graph_context(local)
        debug = local.debug
        local = resolved_config(replace(local, debug=False) if debug else local, context)
        session = None
        if debug:
            try:
                session = DebugSession(debug, gm, example_inputs, local)
            except Exception:
                logger.warning("Cannot initialize debug session", exc_info=True)
        try:
            return _compile_graph(gm, example_inputs, local, context.module.name, session)
        except Exception as error:
            if session is not None:
                session.compilation_failed(error)
            raise

    return backend


tilelang_backend = make_backend()
