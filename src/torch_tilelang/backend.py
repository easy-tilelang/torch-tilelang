"""Dynamo registration and manual FX entry point."""

from __future__ import annotations

from collections.abc import Callable

import warnings

import torch
from torch import fx

from . import semantics
from .compat.profiler import tuning_session
from .compat.tilelang import resolve_graph_context
from .config import GraphConfig
from .errors import UnsupportedGraphError
from .regions import split
from .semantics.addresses import disjoint_storage
from .report import GraphReport, PartitionReport as PartitionReport
from .report import NativeNodeReport as NativeNodeReport


def _reason(gm, bindings):
    hooks = torch.nn.modules.module
    if (
        gm._forward_hooks
        or gm._forward_pre_hooks
        or gm._backward_hooks
        or gm._backward_pre_hooks
        or hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
        or hooks._global_backward_hooks
        or hooks._global_backward_pre_hooks
    ):
        return "module hooks require Torch execution"
    try:
        for node, original in bindings:
            if semantics.expand_module(gm, node) != original:
                return "module configuration changed"
    except UnsupportedGraphError as exc:
        return str(exc)
    return None


def make_backend(config: GraphConfig | None = None) -> Callable:
    defaults = config or GraphConfig()

    def compile_graph(gm: fx.GraphModule, example_inputs, **kwargs):
        cfg = defaults.override(kwargs)
        # Global hooks apply to an exported GraphModule invoked by the caller.
        # Only a graph created by this active Dynamo compile is an internal detail.
        compile_id = torch._guards.CompileContext.current_compile_id()
        internal = compile_id is not None and gm.meta.get("dynamo_compile_id") is compile_id
        target = resolve_graph_context(cfg).module.name
        report = GraphReport()
        debug = None
        if cfg.debug:
            from .debug import Recorder

            try:
                debug = Recorder(gm, cfg, report)
            except OSError as exc:
                warnings.warn(f"Unable to open graph report: {exc}", stacklevel=2)
        program, bindings, disjoint = split(gm, example_inputs, cfg, report, target, debug)
        fallback = None if report.partitions else "no compilable partition"
        report.fallback_reason = _reason(gm, bindings) or fallback

        # FX can compile calls with ordinary placeholders directly. A copied
        # GraphModule would freeze live attributes, so resolve those on the owner.
        if any(n.op in ("get_attr", "call_module") for n in program.nodes):

            def invoke(*args):
                interpreter = fx.Interpreter(gm, graph=program)
                interpreter.extra_traceback = False
                return interpreter.run(*args)
        else:
            invoke = fx.GraphModule({}, program).forward

        def run(*args):
            report.fallback_reason = _reason(gm, bindings) or fallback
            if disjoint and not disjoint_storage(args, disjoint):
                report.fallback_reason = "a write may alias an index dependency"
            if report.fallback_reason:
                if internal:
                    # Accessing code materializes a lazy GraphModule's forward.
                    # Its lazy trampoline would otherwise re-enter Module.__call__.
                    _ = gm.code
                    output = gm.forward(*args)
                else:
                    output = gm(*args)
            else:
                with tuning_session():
                    output = invoke(*args)
            if debug:
                try:
                    debug.publish()
                except OSError as exc:
                    warnings.warn(f"Unable to publish graph report: {exc}", stacklevel=2)
            return output

        run.graph_report = report
        return run

    return compile_graph


def tilelang_backend(gm: fx.GraphModule, example_inputs, **kwargs):
    return make_backend()(gm, example_inputs, **kwargs)
