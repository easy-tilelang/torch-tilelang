"""Static storage lifetimes for rewrites that move computations to a later call."""

from dataclasses import dataclass
from itertools import accumulate
import math

from torch.utils import _pytree
from tilelang import tvm
from tvm import relax

from .layout import storage_op


@dataclass(eq=False)
class _Buffer:
    size: int
    start: int
    last: int


class StorageLiveness:
    """Track the peak bytes of live kernel results in a legalized partition."""

    def __init__(self, body: relax.SeqExpr):
        self._inputs = {}
        self._outputs = {}
        bindings = [binding for block in body.blocks for binding in block.bindings]
        values = {}
        buffers = []

        def allocate(info):
            size = math.prod(map(int, info.shape.values)) * tvm.DataType(info.dtype).bits // 8
            buffer = _Buffer(size, step, step)
            buffers.append(buffer)
            return buffer

        def read(expr):
            if isinstance(expr, relax.Tuple):
                return tuple(map(read, expr.fields))
            if isinstance(expr, relax.TupleGetItem):
                # The whole tuple stays live until its final projection.
                return read(expr.tuple_value)[expr.index]
            if isinstance(expr, relax.Call):
                if storage_op(expr) is not None:
                    return read(expr.args[1])
                self._inputs[expr] = set(read(expr.args[1])) - {None}
                info = expr.struct_info
                grouped = isinstance(info, relax.TupleStructInfo)
                results = tuple(map(allocate, info.fields)) if grouped else (allocate(info),)
                self._outputs[expr] = results
                return results if grouped else results[0]
            # Inputs are caller-owned. Constants are copied on their first read.
            if isinstance(expr, relax.Constant) and expr not in values:
                values[expr] = allocate(expr.struct_info)
            value = values.get(expr)
            for buf in _pytree.tree_leaves(value):
                if buf is not None:
                    buf.last = step
            return value

        for step, binding in enumerate(bindings):
            values[binding.var] = read(binding.value)
        step = len(bindings)
        read(body.body)
        # Launches allocate their outputs before releasing their last inputs.
        self._changes = [0] * (step + 2)
        for buf in buffers:
            self._changes[buf.start] += buf.size
            self._changes[buf.last + 1] -= buf.size
        self._peak = max(accumulate(self._changes))

    def select(self, consumer, producers):
        """Commit single-use producers whose combined move fits the original peak."""
        end = self._outputs[consumer][0].start

        def move(calls):
            delayed = {buf for call in calls for buf in self._inputs[call] if buf.last < end}
            # Removing outputs alone cannot raise the peak.
            changes = self._changes.copy() if delayed else self._changes
            for call in calls:
                for buf in self._outputs[call]:
                    changes[buf.start] -= buf.size
                    changes[buf.last + 1] += buf.size
            for buf in delayed:
                changes[buf.last + 1] += buf.size
                changes[end + 1] -= buf.size
            if delayed and max(accumulate(changes)) > self._peak:
                return False
            self._changes = changes
            for buf in delayed:
                buf.last = end
            return True

        if move(producers):
            return set(producers)
        if len(producers) == 1:
            return set()
        # Retain safe siblings even when the full move would pin large inputs.
        return {call for call in producers if move((call,))}
