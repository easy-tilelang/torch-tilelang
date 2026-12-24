"""Order-preserving horizontal grouping for pure, single-output FX calls."""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import TypeVar

import torch
from torch import fx

from .config import _ScheduleConfig, device_vector_cores

Operand = TypeVar("Operand")
Output = TypeVar("Output")


@dataclass(frozen=True)
class HorizontalRule:
    targets: tuple[Callable, ...]
    max_members: int | None = None

    def __post_init__(self):
        if self.max_members is not None and self.max_members < 2:
            raise ValueError("A horizontal group must accommodate at least two calls")

    def matches(self, node: fx.Node) -> bool:
        return node.op == "call_function" and node.target in self.targets

    def applicable(self, nodes: Sequence[fx.Node]) -> bool:
        # Partition inputs are moved to the front before lowering.
        previous = False
        for node in nodes:
            if node.op == "placeholder":
                continue
            current = self.matches(node)
            if previous and current:
                return True
            previous = current
        return False

    def groups(self, count: int, capacity: int = _ScheduleConfig.num_cores):
        """Balance launches under the rule's resource bound, preserving order."""
        if not count:
            return
        limit = min(capacity, self.max_members) if self.max_members is not None else capacity
        if limit < 2:
            return
        launches = (count + limit - 1) // limit
        width, extra = divmod(count, launches)
        start = 0
        for i in range(launches):
            stop = start + width + (i < extra)
            yield slice(start, stop)
            start = stop


class HorizontalGroups:
    """Outputs belong to one importer invocation and never escape to another graph."""

    def __init__(self, capacity=_ScheduleConfig.num_cores):
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 1:
            raise ValueError("Horizontal capacity must be a positive integer")
        self.capacity = capacity
        self.outputs = {}

    def lower(
        self,
        node: fx.Node,
        available: Collection[fx.Node],
        rule: HorizontalRule,
        match: Callable[[fx.Node], Operand | None],
        emit: Callable[[Sequence[Operand]], Sequence[Output]],
    ) -> Output | None:
        if self.capacity == 1:
            return None
        if node in self.outputs:
            return self.outputs.pop(node)
        # Keep the available set fixed until the entire independent run is known.
        calls, operands = [], []
        cursor = node
        while rule.matches(cursor) and all(x in available for x in cursor.all_input_nodes):
            args = match(cursor)
            if args is None:
                break
            calls.append(cursor)
            operands.append(args)
            cursor = cursor.next

        for span in rule.groups(len(calls), self.capacity):
            members = calls[span]
            if len(members) > 1:
                self.outputs.update(zip(members, emit(operands[span]), strict=True))
        # A singleton (including a possible tail with a limit of two) is
        # lowered normally when the importer visits that call.
        return self.outputs.pop(node, None)


def core_ranges(tiles: Sequence[int], cores: int) -> list[range]:
    """Assign spare cores to the member with most tiles per core."""
    if not tiles or min(tiles) < 1 or cores < 1:
        raise ValueError("Positive tile counts and core budget required")
    if len(tiles) > cores:
        # A pre-lowered module may be compiled with a smaller grid.
        return [range(i % cores, i % cores + 1) for i in range(len(tiles))]
    widths = [1] * len(tiles)
    for _ in range(min(sum(tiles), cores) - len(tiles)):
        index = max(range(len(tiles)), key=lambda i: tiles[i] / widths[i])
        widths[index] += 1
    spans = []
    start = 0
    for width in widths:
        spans.append(range(start, start + width))
        start += width
    return spans


def balanced_core_ranges(tiles: Sequence[int], cores: int, *, weights: Sequence[int]) -> list[range]:
    """Minimize peak work, breaking ties by the number of serial rounds.

    A core runs its groups sequentially. Each round processes at most one
    tile per core. A weight is the relative cost of a full tile.
    """
    original = core_ranges(tiles, cores)
    total = sum(tiles)
    if total <= cores:
        return original

    work = [count * weight for count, weight in zip(tiles, weights, strict=True)]
    target = (sum(work) + cores - 1) // cores
    order = sorted(range(len(work)), key=work.__getitem__, reverse=True)

    def plan(rounding=None):
        spans = original.copy()
        loads = [0] * cores
        rounds = [0] * cores
        for i in order:
            if rounding is not None:
                width = min(tiles[i], max(1, (work[i] + rounding) // target))
                spans[i] = _lightest_range(loads, width)
            width = len(spans[i])
            steps = (tiles[i] + width - 1) // width
            for core in spans[i]:
                loads[core] += steps * weights[i]
                rounds[core] += steps
        return (max(loads), max(rounds)), spans

    best, spans = plan()
    if best == (target, (total + cores - 1) // cores):
        return spans
    # Rounding up lets a dominant group use the full grid. Rounding to
    # nearest avoids crowding out smaller groups when several are large.
    for rounding in (target - 1, target // 2):
        peak, candidate = plan(rounding)
        if peak < best:
            best, spans = peak, candidate
    return spans


def _lightest_range(loads: list[int], width: int) -> range:
    def cost(start):
        window = loads[start:start + width]
        return max(window), sum(window)

    start = min(range(len(loads) - width + 1), key=cost)
    return range(start, start + width)


def vector_core_budget(device: torch.device, configured: int) -> int:
    """Respect the graph budget and the available vector cores on this NPU."""
    return min(configured, device_vector_cores(device) or configured)
