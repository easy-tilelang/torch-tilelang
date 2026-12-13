"""Plan independent FX regions without reordering across other graph nodes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from . import indexed
from .schedules.ascend.space import vector_schedules
from .tuning import Tunable


@dataclass(frozen=True)
class HorizontalRule:
    match: Callable
    build: Callable


def independent_regions(graph, placeholders, rules):
    """Only group consecutive, live, pure nodes with no internal data edges."""
    pending = {}  # Insertion order is the output order.
    current = None
    for node in graph.nodes:
        rule = next((r for r in rules if node.users and r.match(node, placeholders)), None)
        if pending and (current != rule or any(n in pending for n in node.all_input_nodes)):
            yield tuple(pending), current
            pending.clear()
        if rule is not None:
            pending[node] = None
        current = rule
    if pending:
        yield tuple(pending), current


def horizontal_regions(graph, placeholders):
    rules = (HorizontalRule(indexed.match, Tunable(indexed.build_indexed_sums, vector_schedules)),)
    for nodes, rule in independent_regions(graph, placeholders, rules):
        yield nodes, rule.build
