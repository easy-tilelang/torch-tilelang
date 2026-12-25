"""Choose materialization boundaries by walking backward from each store."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

from .ir import Graph, Group, Value, leaves, reachable, transform

MAP = frozenset(
    "add sub mul div relu sigmoid exp sqrt rsqrt silu gelu cast broadcast abs reciprocal sign maximum minimum clamp relu6 hardsigmoid hardswish leaky_relu elu selu repeat".split()
)
REDUCE = frozenset("mean sum amax softmax rms_norm".split())
MATRIX = {"mm", "bmm"}


@dataclass(frozen=True)
class Policy:
    inline: bool = False
    bags: int = 1
    sparse: bool = False
    normalize: bool = False
    matrix: bool = True
    parallel_maps: bool = False


def consumers(graph):
    users = defaultdict(set)
    for node in reachable(graph):
        for p in node.parents:
            users[p].add(node)
    for x in leaves(graph.outputs):
        users[x].add(None)
    return users


def _dot(node, users):
    if node.op != "gather":
        return None
    source, i, j = node.args
    if source.op != "bmm" or not source.attrs[0] or len(users[source]) != 1:
        return None
    x, y = source.parents
    if x.spec.shape[-1] <= 1 or i.spec.size >= source.spec.size // x.spec.shape[0]:
        return None
    return Value("indexed_dot", node.spec, (x, y, i, j), name=node.name)


def _normalization(node, users):
    """Match closed recurrences x <- x / (reduce_sum(x) + c)."""
    steps = []
    current = node
    while current.op == "div" and len(current.parents) == 2:
        x, denominator = current.parents
        if denominator.op != "add" or len(users[denominator]) != 1 or len(denominator.parents) != 1:
            break
        (reduced,) = denominator.parents
        if reduced.op != "sum" or reduced.parents != (x,) or len(users[reduced]) != 1 or not reduced.attrs[1]:
            break
        axis = reduced.attrs[0]
        if axis < len(x.spec.shape) - 2 or x.spec != node.spec or x.spec.dtype != "float32":
            break
        eps = next(a for a in denominator.args if not isinstance(a, Value))
        if not math.isfinite(eps) or not 2**-126 <= eps <= 3.4028235e38 or steps and (steps[-1][0] == axis or steps[-1][1] != eps):
            break
        steps.append((axis, float(eps)))
        current = x
        if users[x] != {reduced, next(iter(users[denominator]))}:
            break
    if len(steps) >= 2 and len(node.spec.shape) >= 2 and min(node.spec.shape[-2:]) > 1 and max(node.spec.shape[-2:]) <= 8:
        return Value("normalize", node.spec, (current,), tuple(reversed(steps)), node.name)
    return None


def rewrite(graph, policy):
    if not (policy.normalize or policy.sparse):
        return graph
    users = consumers(graph)
    mapped = {x: x for x in graph.inputs}

    def visit(node):
        if node not in mapped:
            result = policy.sparse and _dot(node, users) or policy.normalize and _normalization(node, users) or node
            args = tuple(visit(a) if isinstance(a, Value) else a for a in result.args)
            mapped[node] = (
                result if args == result.args else Value(result.op, result.spec, args, result.attrs, result.name, result.autocast_sensitive)
            )
        return mapped[node]

    return Graph(graph.inputs, transform(graph.outputs, visit))


def _can_inline(node, cluster, root, policy):
    ops = {v.op for v in cluster}
    if not policy.inline:
        return False
    if node.op == "cat":
        return root.op == "cast" and len(cluster) == 1 and root.spec.dtype == "float32"
    if ops & (MATRIX | {"cat", "gather", "bag", "normalize", "indexed_dot", "view"}):
        return False
    if node.op in MATRIX:
        # Unary casts directly after a matrix product can share its final store.
        if ops == {"cast"}:
            return policy.matrix and node.spec.shape == root.spec.shape
        if not policy.matrix or not ops <= {"add", "relu"} or len(cluster) > 2:
            return False
        if node.spec != root.spec or root.op not in ("relu", "add"):
            return False
        if "add" in ops:
            add = next(v for v in cluster if v.op == "add")
            if (
                len(node.args) != 2
                or node not in add.parents
                or len(add.parents) != 2
                or len(set(add.parents)) != 2
                or add.spec != node.spec
                or len(ops) != len(cluster)
                or any(v.spec.dtype != node.spec.dtype for v in add.parents)
            ):
                return False
        return True
    if node.op in REDUCE:
        row = node.args[0].spec.shape
        same_row = node.attrs == (len(row) - 1, True) and root.spec.shape == row
        return not ops & REDUCE and (root.spec.shape == node.spec.shape or same_row) and node.op not in ("softmax", "rms_norm")
    if node.op not in MAP or "rms_norm" in ops:
        return False
    if "softmax" in ops:
        return node.op == "mul" and len(node.parents) == 1 and node.spec == root.spec
    return True


def _group(nodes, outputs):
    members = set(nodes)
    refs = dict.fromkeys(p for n in nodes for p in n.parents if p not in members)
    return Group(tuple(refs), tuple(nodes), tuple(outputs))


def plan(graph, policy=Policy()):
    """Construct a DAG of launches. A horizontal group never crosses a dependency."""
    graph = rewrite(graph, policy)
    order = list(reachable(graph))
    users = consumers(graph)
    levels = dict.fromkeys(graph.inputs, 0)
    bags = defaultdict(list)
    for v in order:
        level = max((levels[p] for p in v.parents), default=0)
        if v.op == "bag":
            bags[level].append(v)
            level += 1
        levels[v] = level
    producer = {}
    if policy.bags > 1:
        for row in bags.values():
            for start in range(0, len(row), policy.bags):
                part = row[start : start + policy.bags]
                if len(part) > 1:
                    producer.update(dict.fromkeys(part, _group(part, part)))
    rank = {v: i for i, v in enumerate(order)}
    for root in reversed(order):
        if root in producer:
            continue
        cluster = {root}
        pending = list(root.parents)
        while pending:
            node = pending.pop()
            if node not in rank or node in producer or node in cluster or not users[node] <= cluster:
                continue
            if _can_inline(node, cluster, root, policy):
                cluster.add(node)
                pending.extend(node.parents)
        group = _group(sorted(cluster, key=rank.get), (root,))
        producer.update(dict.fromkeys(cluster, group))

    if policy.parallel_maps:
        # Siblings at the same dependency depth cannot consume each other.
        levels = dict.fromkeys(graph.inputs, 0)
        rows = defaultdict(list)
        for v in order:
            levels[v] = 1 + max(levels[p] for p in v.parents)
            group = producer[v]
            if group.root == v and all(n.op in MAP for n in group.nodes):
                rows[levels[v], v.spec.size].append(group)
        for row in rows.values():
            for start in range(0, len(row), 8):
                part = row[start : start + 8]
                if len(part) > 1:
                    combined = _group([n for g in part for n in g.nodes], [g.root for g in part])
                    producer.update(dict.fromkeys(combined.outputs, combined))

    launches = []
    materialized = set(graph.inputs)

    def schedule(v):
        if v not in materialized:
            group = producer[v]
            for p in group.inputs:
                schedule(p)
            launches.append(group)
            materialized.update(group.outputs)

    for v in leaves(graph.outputs):
        schedule(v)
    return graph, tuple(launches)
