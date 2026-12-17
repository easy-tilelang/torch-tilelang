"""View and metadata operations that cannot form standalone compute regions."""

import math

import torch

from ..errors import UnsupportedGraphError
from ..fx_ops import CAST_METHODS, cast_args, reshape_contiguous, softmax_args, transpose_contiguous, transpose_view_input
from ..fx_views import resolve_view_shape
from ..ops.matching import FLOAT_DTYPES
from .core import Call


def is_dtype_query(node):
    return node.op == "call_function" and node.target is getattr and len(node.args) == 2 and node.args[1] == "dtype"


def dtype_operand(node, name):
    """Only these argument positions can consume a local dtype instead of a tensor."""
    if name == "to" and "tensor" not in node.kwargs:
        return cast_args(node).target
    if name == "softmax":
        return softmax_args(node).dtype
    return None


def keep_views_local(boundaries):
    """Neither a dtype nor a copy replacing a view can be a partition output."""
    uses = [(node, user) for node in boundaries if is_dtype_query(node) or node.target is transpose_contiguous
            for user in node.users if user.op.startswith("call_")]
    while uses:
        # A new native call can itself separate another query from a consumer.
        regions = {}
        start = None
        for node, reason in boundaries.items():
            if reason is not None:
                start = node
            else:
                regions[node] = start
        pending = []
        for source, user in uses:
            if source in regions and user in regions and regions[source] == regions[user]:
                pending.append((source, user))
                continue
            kind = "dtype queries" if is_dtype_query(source) else "materialized transpose views"
            for node in (source, user):
                boundaries[node] = boundaries[node] or f"{kind} cannot cross partition boundaries"
        if len(pending) == len(uses):
            break
        uses = pending


def standalone_reason(node):
    if transpose_view_input(node) is not None:
        return "standalone matrix views stay native"
    if node.target is reshape_contiguous:
        return "standalone reshape views stay native"
    if is_dtype_query(node) or (node.op == "call_method" and node.target in CAST_METHODS):
        return "standalone dtype conversions stay native"
    return None


def supported_cast_args(node):
    """Only a floating dtype change can be lowered to a Relax cast."""
    args = cast_args(node)
    if args.device is not None or args.copy is not False or args.memory_format not in (None, torch.preserve_format):
        raise UnsupportedGraphError("Graph casts require conversion without device, copy, or layout changes")
    if type(args.non_blocking) is not bool:
        raise UnsupportedGraphError("Graph casts require a static non_blocking flag")
    if isinstance(args.target, torch.dtype) and str(args.target).removeprefix("torch.") not in FLOAT_DTYPES:
        raise UnsupportedGraphError("to requires a supported floating point output dtype")
    return args


def cast(call: Call):
    args = supported_cast_args(call.node)
    x, target = call.inputs[args.input], call.inputs.get(args.target)
    if x and target and x.requires_transfer(target.device):
        return "Cross-device conversions require native Torch"
    if x and call.output and x.dtype == call.output.dtype:
        return "same-dtype conversion may return the input"
    return call.check_floating()


def view(call: Call):
    x = next(iter(call.inputs.values()), None)
    if x is None:
        return None
    if call.name == "reshape_contiguous":
        if resolve_view_shape(call.node.args[1], math.prod(x.shape)) is None:
            return "reshape_contiguous requires matching element counts"
    elif call.name == "transpose_contiguous":
        if x.ndim != 3:
            return "transpose_contiguous requires a rank-3 tensor"
        return call.check_floating()
    elif x.ndim != 2 or any(size <= 1 for size in x.shape):
        return "Matrix transpose views require a non-degenerate matrix"
    return None


def dtype_query(call: Call):
    if any(user.op == "output" for user in call.node.users):
        return "a dtype returned by the graph stays native"
    return call.check_floating()
