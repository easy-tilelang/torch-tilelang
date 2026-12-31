"""Device-independent, immutable tensor dataflow."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

import torch


@dataclass(frozen=True)
class Spec:
    shape: tuple[int, ...]
    dtype: str
    transpose: bool = False
    alignment: int = 4

    @property
    def physical(self):
        return self.shape[::-1] if self.transpose else self.shape

    @property
    def size(self):
        return prod(self.shape)

    @property
    def torch_dtype(self):
        return getattr(torch, self.dtype)


@dataclass(frozen=True, eq=False)
class Value:
    op: str
    spec: Spec
    args: tuple[Value | int | float, ...] = ()
    attrs: tuple = ()
    name: str = ""
    autocast_sensitive: bool = False

    @property
    def parents(self):
        return tuple(x for x in self.args if isinstance(x, Value))


@dataclass(frozen=True)
class Group:
    """One launch. Inputs and outputs are ordered as in the device ABI."""

    inputs: tuple[Value, ...]
    nodes: tuple[Value, ...]
    outputs: tuple[Value, ...]

    @property
    def root(self):
        return self.outputs[0]


@dataclass(frozen=True)
class Graph:
    inputs: tuple[Value, ...]
    outputs: object


def leaves(tree):
    if isinstance(tree, (tuple, list)):
        for item in tree:
            yield from leaves(item)
    else:
        yield tree


def transform(tree, apply):
    if isinstance(tree, (tuple, list)):
        return tuple(transform(x, apply) for x in tree)
    return apply(tree)


def postorder(roots, parents, ready=()):
    """Visit dependencies once in argument order, independent of Python stack depth."""
    visited = set(ready)
    for root in roots:
        stack = [(root, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                yield node
            elif node not in visited:
                visited.add(node)
                stack.append((node, True))
                stack.extend((p, False) for p in reversed(parents(node)))


def reachable(graph):
    """Topological order from the public outputs. Unused work disappears here."""
    return postorder(leaves(graph.outputs), lambda v: v.parents, graph.inputs)
