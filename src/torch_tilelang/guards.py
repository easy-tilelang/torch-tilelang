"""Bind dynamic access constraints to value slots in a graph execution plan."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .ops.indexing import index_bounds


class IndexGuard(NamedTuple):
    slot: int
    axis: int
    extent: int

    def check(self, values):
        # Ascend launches cannot return a Python error. Read the live vector
        # on the current stream and reduce on CPU before any indirect load.
        # In-place updates can change its range without changing its storage.
        low, high = torch.aminmax(values[self.slot].cpu())
        lo, hi = int(low), int(high)
        if lo < -self.extent or hi >= self.extent:
            bad = lo if lo < -self.extent else hi
            raise IndexError(f"index {bad} is out of bounds for dimension {self.axis} with size {self.extent}")


class GuardPlan:
    """Hoist input checks, leaving intermediate checks with their consumers."""

    def __init__(self, functions, num_inputs):
        self._bounds = {name: index_bounds(func) for name, func in functions.items()}
        self._num_inputs = num_inputs
        self._inputs = {}

    def bind(self, name, inputs) -> tuple[IndexGuard, ...]:
        # One PrimFunc may serve multiple calls with different operands.
        local = []
        for bound in self._bounds[name]:
            slot = inputs[bound.operand]
            guard = IndexGuard(slot, bound.axis, bound.extent)
            if slot < self._num_inputs:
                self._inputs.setdefault((slot, bound.extent), guard)
            else:
                local.append(guard)
        return tuple(local)

    @property
    def input_guards(self):
        return tuple(self._inputs.values())

    @property
    def has_guards(self):
        return any(self._bounds.values())
