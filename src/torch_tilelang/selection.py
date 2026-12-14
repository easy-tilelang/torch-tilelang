"""Measure competing FX slices and materialize one verified regional runner."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import operator
from statistics import median

import torch
from torch import fx
from torch.fx.passes.utils.fuser_utils import fuse_as_graphmodule

from .compat.tilelang import KernelReport
from .fusion import FusionDecision, SelectedRunner, select_fusion
from .ordered import Proposal
from .tuning import Trial, Tunable, select_schedule


@dataclass
class GroupReport:
    rule: str
    node_names: tuple[str, ...]
    decision: FusionDecision
    selected: bool = False
    rejection: str | None = None
    schedule: str = "configured"
    trials: tuple[Trial, ...] = ()
    kernels: tuple[KernelReport, ...] = ()


@dataclass
class _Choice:
    proposal: Proposal
    report: GroupReport
    runner: Callable
    inputs: tuple[fx.Node, ...]
    outputs: tuple[fx.Node, ...]


def best_intervals(size, intervals):
    """Weighted interval scheduling in FX order. Keep the first solution on ties."""
    ending = [[] for _ in range(size + 1)]
    for index, (start, stop, gain) in enumerate(intervals):
        ending[stop].append((start, gain, index))
    scores = [0.0] * (size + 1)
    previous = [None] * (size + 1)
    for stop in range(1, size + 1):
        scores[stop] = scores[stop - 1]
        for start, gain, index in ending[stop]:
            if scores[start] + gain > scores[stop]:
                scores[stop] = scores[start] + gain
                previous[stop] = (start, index)
    result = []
    while size:
        if previous[size] is None:
            size -= 1
        else:
            size, index = previous[size]
            result.append(index)
    return result[::-1]


class _Group(torch.nn.Module):
    def __init__(self, runner):
        super().__init__()
        self.runner = runner

    def forward(self, *args):
        return self.runner(*args)


def _compose(original, nodes, choices):
    """Generate straight-line FX with calls to selected groups and native gaps."""
    graph = fx.Graph()
    env, modules, reduced = {}, dict(original.named_modules()), {}
    starts = {nodes[c.proposal.start]: c for c in choices}
    covered = {n for c in choices for n in nodes[c.proposal.start:c.proposal.stop]}
    # FX extraction creates placeholders at first use. A horizontal group
    # needs all its arguments before its first call, including later inputs.
    for node in original.graph.nodes:
        if node.op == "placeholder":
            env[node] = graph.node_copy(node)
            reduced[node] = False
    for node in original.graph.nodes:
        if node.op == "placeholder":
            continue
        if node in starts:
            choice = starts[node]
            name = f"_group_{choice.proposal.start}"
            while name in modules:
                name += "_"
            modules[name] = _Group(choice.runner)
            call = graph.call_module(name, tuple(env[n] for n in choice.inputs))
            inherited = any(reduced[n] for n in choice.inputs)
            flags = getattr(choice.runner, "output_reductions", None)
            for i, output in enumerate(choice.outputs):
                env[output] = call if len(choice.outputs) == 1 else graph.call_function(operator.getitem, (call, i))
                reduced[output] = inherited or (flags[i] if flags is not None else getattr(choice.runner, "has_reduction", False))
        elif node not in covered:
            env[node] = graph.node_copy(node, env.__getitem__)
            reduced[node] = any(reduced[n] for n in node.all_input_nodes)
    runner = fx.GraphModule(modules, graph)
    runner.kernel_count = sum(c.runner.kernel_count for c in choices)
    runner.kernel_reports = tuple(
        kernel for choice in choices for kernel in getattr(choice.runner, "kernel_reports", ())
    )
    output = next(n for n in original.graph.nodes if n.op == "output")
    runner.output_reductions = tuple(reduced[n] for n in torch.utils._pytree.tree_leaves(output.args[0]))
    runner.has_transpose_views = any(getattr(c.runner, "has_transpose_views", False) for c in choices)
    return runner


def select_region(original, args, config, report, proposals):
    groups = []
    nodes = [n for n in original.graph.nodes if n.op.startswith("call_")]
    choices, intervals = [], []
    interpreter = None
    for proposal in proposals:
        start, stop, build = proposal.start, proposal.stop, proposal.build
        if start == 0 and stop == len(nodes):
            gm, inputs, outputs, values = original, (), (), args
        else:
            gm, inputs, outputs = fuse_as_graphmodule(original, nodes[start:stop], "Candidate")
            if interpreter is None:
                # Only pure regions reach this point. Evaluate intermediates once
                # for all competitors, never capture them in the cached runner.
                interpreter = fx.Interpreter(original, garbage_collect_values=False)
                interpreter.run(*args)
            values = tuple(interpreter.env[n] for n in inputs)
        runner, trial, trials = select_schedule(build, gm, values, config, select_fusion)
        decision = trial.decision
        rule = build.build if isinstance(build, Tunable) else build
        rule = rule if hasattr(rule, "__qualname__") else type(rule)
        group = GroupReport(f"{rule.__module__}.{rule.__qualname__}", report.node_names[start:stop], decision,
                            schedule=trial.schedule, trials=trials)
        groups.append(group)
        if decision.accepted:
            gain = median(decision.baseline_device_ms) - median(decision.candidate_device_ms)
            intervals.append((start, stop, gain))
            choices.append(_Choice(proposal, group, runner, inputs, outputs))
        else:
            group.rejection = decision.reason

    winners = best_intervals(len(nodes), intervals)
    chosen = set(winners)
    for i, choice in enumerate(choices):
        if i not in chosen:
            choice.report.rejection = "overlaps a higher or equal gain selection"
    if not winners:
        report.groups = groups
        return original.forward, "no profitable fusion group"
    selected = [choices[i] for i in winners]
    if len(selected) == 1 and selected[0].proposal.stop - selected[0].proposal.start == len(nodes):
        # A full-span measurement already compared the exact final callables.
        result = SelectedRunner(selected[0].runner, selected[0].report.decision)
    else:
        result = select_fusion(original.forward, _compose(original, nodes, selected), args, config)
    decision = result.fusion_decision
    for choice in selected:
        choice.report.selected = decision.accepted
        if decision.accepted:
            choice.report.kernels = getattr(choice.runner, "kernel_reports", ())
        else:
            choice.report.rejection = f"region rejected: {decision.reason}"
    report.groups = groups
    return result, None if decision.accepted else decision.reason
