"""Recognize repeated row/column normalization and describe it as pure TE."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import fx
from tvm import te, tirx

from ..errors import UnsupportedGraphError
from ..fx_ops import function_name, reduction_args
from .matching import match_buffers, matches_te

MARKER = "tl.normalization_steps"
MAX_STEPS = 64


def _valid_epsilon(value):
    # Keep the offset positive even on devices that flush subnormals.
    limits = torch.finfo(torch.float32)
    return limits.tiny <= value <= limits.max


def supported_matrix(shape):
    """Bound the live FP32 values in each SIMT lane."""
    return (len(shape) >= 2 and all(2 <= d <= 8 for d in shape[-2:])
            and math.prod(shape[-2:]) <= 32 and 0 < math.prod(shape) < 2**31)


class Step(NamedTuple):
    source: fx.Node
    total: fx.Node
    offset: fx.Node
    result: fx.Node
    dim: int
    epsilon: float


def _op(node):
    if isinstance(node, fx.Node):
        if node.op == "call_method":
            return node.target
        if node.op == "call_function":
            return function_name(node.target)
    return None


def _step(node):
    # Call identities, effects and overloads are checked by fx_to_relax.
    if _op(node) not in ("div", "divide", "truediv", "true_divide") or len(node.args) != 2 or node.kwargs:
        return None
    source, offset = node.args
    if _op(offset) != "add" or len(offset.args) != 2 or offset.kwargs or len(offset.users) != 1:
        return None
    total, epsilon = offset.args
    if (_op(total) != "sum" or len(total.users) != 1 or type(epsilon) not in (int, float)
            or not _valid_epsilon(epsilon)):
        return None
    try:
        args = reduction_args(total)
    except UnsupportedGraphError:
        return None
    dim = args.dim
    if isinstance(dim, tuple) and len(dim) == 1:
        dim = dim[0]
    if args.input is not source or not args.keepdim or args.dtype is not None or type(dim) is not int:
        return None
    return Step(source, total, offset, node, dim, float(epsilon))


def _successor(step):
    """Find the next divide only when it and its sum consume the entire result."""
    users = step.result.users
    if len(users) == 2:
        for node in users:
            following = _step(node)
            if (following and following.source is step.result and following.total in users
                    and following.epsilon == step.epsilon and following.dim != step.dim):
                return following
    return None


def applicable(nodes):
    """Check dataflow before the importer knows the input ranks."""
    return any(_successor(step) for node in nodes if (step := _step(node)))


def _axis(step, rank):
    return step.dim if step.dim < 0 else step.dim - rank


class ChainMatcher:
    """Finish each group at its last divide, using the actual imported rank."""

    def __init__(self):
        self.pending = {}

    def consume(self, node, env):
        step = _step(node)
        if step is None:
            return None
        # keepdim preserves the rank throughout the chain. FX metadata may
        # be absent or refer to an earlier input specialization.
        rank = env[step.source].struct_info.ndim
        axis = _axis(step, rank)
        if axis not in (-1, -2):
            return None
        group = self.pending.pop(step.source, [])
        group.append(step._replace(dim=axis))
        following = _successor(step)
        if len(group) < MAX_STEPS and following and _axis(following, rank) == -3 - axis:
            self.pending[node] = group
            return None
        return group if len(group) >= 2 else None


def _normalize(x, axis, epsilon):
    shape = x.shape
    reduced = [*shape]
    reduced[axis] = 1
    k = te.reduce_axis((0, shape[axis]), name="k")

    def reduction(*coords):
        indices = list(coords)
        indices[axis] = k
        return te.sum(x[tuple(indices)], axis=k)

    total = te.compute(reduced, reduction, name="sum")

    def scale(*coords):
        indices = list(coords)
        indices[axis] = 0
        return x[coords] / (total[tuple(indices)] + tirx.const(epsilon, "float32"))

    return te.compute(shape, scale, name="normalize")


def alternating_normalization(x, axis, steps, epsilon):
    for _ in range(steps):
        x = _normalize(x, axis, epsilon)
        axis = -3 - axis
    return x


def lower_chain(group, source, builder):
    info = source.struct_info
    shape = tuple(map(int, info.shape.values))
    if str(info.dtype) != "float32" or not supported_matrix(shape):
        return None
    axis, steps, epsilon = group[0].dim, len(group), group[0].epsilon
    return builder.emit_te(
        lambda x: alternating_normalization(x, axis, steps, epsilon), source,
        primfunc_name_hint="alternating_normalization",
        primfunc_attrs={MARKER: steps, "tl.first_axis": axis, "tl.epsilon": tirx.FloatImm("float32", epsilon)},
    )


def match_normalization(func):
    """Reject invalid dispatch metadata and verify every reduction and divisor."""
    steps = func.attrs.get(MARKER)
    axis = func.attrs.get("tl.first_axis")
    epsilon = func.attrs.get("tl.epsilon")
    if (not isinstance(steps, (int, tirx.IntImm)) or not 2 <= int(steps) <= MAX_STEPS
            or not isinstance(axis, (int, tirx.IntImm)) or int(axis) not in (-1, -2)
            or not isinstance(epsilon, tirx.FloatImm) or epsilon.dtype != "float32"
            or not _valid_epsilon(float(epsilon))):
        return None
    if len(func.params) != 2 or func.params[0] not in func.buffer_map:
        return None
    signature = (len(func.buffer_map[func.params[0]].shape), ("float32",))
    buffers = match_buffers(func, signature, signature)
    if buffers is None:
        return None
    shape = tuple(map(int, buffers[0].shape))
    if not supported_matrix(shape) or tuple(map(int, buffers[1].shape)) != shape:
        return None
    params = int(axis), int(steps), float(epsilon)
    if matches_te(func, lambda x: alternating_normalization(x, *params)):
        return (shape, *params)
    return None
