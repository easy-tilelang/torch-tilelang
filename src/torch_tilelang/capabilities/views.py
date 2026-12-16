"""View and metadata operations that cannot form standalone compute regions."""

import math

import torch

from ..fx_ops import reshape_contiguous, transpose_view_input
from ..fx_views import resolve_view_shape
from ..ops.matching import FLOAT_DTYPES
from .core import Call


CAST_METHODS = {"to", "type_as", "float", "half", "bfloat16"}


def is_dtype_query(node):
    return node.op == "call_function" and node.target is getattr and len(node.args) == 2 and node.args[1] == "dtype"


def keep_metadata_local(boundaries):
    """A dtype is not a tensor. Both ends of a cross-region use must stay native."""
    uses = [(query, user) for query in boundaries if is_dtype_query(query)
            for user in query.users if user.op == "call_method" and user.target == "to"]
    while uses:
        # A new native call can itself separate another query from its cast.
        regions = {}
        start = None
        for node, reason in boundaries.items():
            if reason is not None:
                start = node
            else:
                regions[node] = start
        pending = []
        for query, user in uses:
            if query in regions and user in regions and regions[query] == regions[user]:
                pending.append((query, user))
                continue
            for node in (query, user):
                boundaries[node] = boundaries[node] or "dtype queries cannot cross partition boundaries"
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


def cast(call: Call):
    node = call.node
    if node.kwargs.get("memory_format") not in (None, torch.preserve_format):
        return "dtype conversion requires the original memory format"
    if call.name == "to" and (len(node.args) > 2 or node.kwargs.get("device") is not None or node.kwargs.get("copy", False)):
        return "to requires a single dtype without device or copy changes"
    if call.name == "to":
        dtype = node.args[1] if len(node.args) == 2 else node.kwargs.get("dtype")
        if isinstance(dtype, torch.dtype) and str(dtype).removeprefix("torch.") not in FLOAT_DTYPES:
            return "to requires a supported floating point output dtype"
    x = call.first()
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
    if not all(user.op == "call_method" and user.target == "to" for user in call.node.users):
        return "dtype query outside a conversion stays native"
    return None
