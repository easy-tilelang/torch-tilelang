"""Order-preserving horizontal grouping for pure, single-output FX calls."""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import TypeVar

import torch
from torch import fx

from .config import _ScheduleConfig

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


def vector_core_budget(device: torch.device, configured: int) -> int:
    """Respect the graph budget and the available vector cores on this NPU."""
    if device.type != "npu":
        return configured
    properties = torch.npu.get_device_properties(device)
    available = getattr(properties, "vector_core_num", None)
    return min(configured, available) if isinstance(available, int) and available > 0 else configured
