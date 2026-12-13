"""Contiguous dataflow regions and competing fusion proposals in FX order."""

from __future__ import annotations

from itertools import groupby

from .frontend import UnsupportedGraphError, fx_to_relax, validate_inputs
from .fusion import make_fusion_candidate
from .fx_ops import transpose_view_input
from .ordered import (
    NativeNodeReport, PartitionPlan, Proposal, only_views_and_casts, ordered_nodes,
    discover_candidates, extract_regions, target_name,
)
from .runtime import build_runner


def build_relax_group(gm, inputs, config):
    views = any(transpose_view_input(n) is not None for n in gm.graph.nodes)
    validate_inputs(inputs, allow_storage_offset=True, allow_transpose=True, transpose_views=views)
    mod = fx_to_relax(gm, inputs, matrix_matmul_only=True)
    runner = build_runner(make_fusion_candidate(mod), config)
    runner._check_device(inputs[0].device)
    if not runner.kernel_count:
        raise UnsupportedGraphError("No executable kernels in group")
    return runner


def _connected_runs(window, links):
    # Only edges internal to this window connect nodes. Sharing an external
    # argument does not imply a data dependency. Never reorder interleaved runs.
    parents = dict(zip(window, window))

    def root(node):
        while parents[node] is not node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    for node in window:
        for source in node.all_input_nodes:
            if source in parents:
                parents[root(node)] = root(source)
        if node in links:
            parents[root(node)] = root(node.prev)
    for _, run in groupby(window, root):
        yield list(run)


def _proposals(nodes, starts, supported):
    for i, node in enumerate(nodes):
        for size, build in starts.get(node, ()):
            yield Proposal(i, i + size, build)
    # Maximal Relax-compatible spans can compete with compound rules.
    for ok, span in groupby(range(len(nodes)), lambda i: nodes[i] in supported):
        if not ok:
            continue
        indices = list(span)
        if len(indices) > 1 and not only_views_and_casts(nodes[i] for i in indices):
            yield Proposal(indices[0], indices[-1] + 1, build_relax_group)


def partition_regions(gm, placeholders, support, report, candidates):
    starts, covered, links = {}, set(), set()
    for nodes, build in discover_candidates(gm.graph, placeholders, candidates, True):
        starts.setdefault(nodes[0], []).append((len(nodes), build))
        covered.update(nodes)
        links.update(nodes[1:])

    supported, eligible, reasons = set(), set(), {}
    for node, reason in ordered_nodes(gm, placeholders, support, validate_inputs):
        if not node.op.startswith("call_"):
            continue
        if reason is None:
            supported.add(node)
        if reason is None or node in covered:
            eligible.add(node)
        else:
            reasons[node] = reason

    regions = []
    for ok, window in groupby(gm.graph.nodes, eligible.__contains__):
        if not ok:
            continue
        for nodes in _connected_runs(list(window), links):
            proposals = tuple(_proposals(nodes, starts, supported))
            if not proposals:
                reasons.update((n, "no multi-operator fusion candidate") for n in nodes)
                continue
            plan = PartitionPlan(tuple(n.name for n in nodes), tuple(map(target_name, nodes)), proposals=proposals)
            regions.append((nodes, plan))
    report.native_nodes.extend(NativeNodeReport(n.name, target_name(n), reasons[n]) for n in gm.graph.nodes if n in reasons)
    return extract_regions(gm, regions, direct_calls=True)
