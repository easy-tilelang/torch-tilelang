"""Admit only reshapes whose Torch storage contract the view runner preserves."""

from __future__ import annotations

import math

import torch
from torch import fx

from .fx_ops import bind_exact_args, example_value, function_name, has_known_dense_result, is_plain_reshape_source, reshape_contiguous


def is_reshape_call(node: fx.Node) -> bool:
    """Find raw view/reshape calls, including unsupported overloads, before TVM dispatch."""
    if node.op == "call_method":
        return node.target in ("view", "reshape")
    return node.op == "call_function" and function_name(node.target) in ("view", "reshape")


def _bind_shape(node: fx.Node) -> tuple[fx.Node, tuple[int, ...], bool] | None:
    """Tensor methods support variadic sizes. Function and ATen calls take a sequence."""
    target = node.target
    if node.op == "call_method" or target in (torch.Tensor.view, torch.Tensor.reshape):
        if not node.args:
            return None
        view = target == "view" or target is torch.Tensor.view
        if len(node.args) > 1 and not node.kwargs and type(node.args[1]) is int:
            return node.args[0], node.args[1:], view
        names = ("self", "size" if view else "shape")
    elif target is torch.reshape:
        names, view = ("input", "shape"), False
    elif target is torch.ops.aten.view.default:
        names, view = ("self", "size"), True
    elif target is torch.ops.aten.reshape.default:
        names, view = ("self", "shape"), False
    else:
        return None
    args = bind_exact_args(node, names)
    if args is None or not isinstance(args[1], (tuple, list)):
        return None
    return args[0], tuple(args[1]), view


def _static_shape(shape):
    return all(type(dim) is int and (dim == -1 or dim > 0) for dim in shape) and shape.count(-1) <= 1


def resolve_view_shape(shape: tuple[int, ...], numel: int) -> tuple[int, ...] | None:
    """Resolve one inferred dimension against the current specialization."""
    if not _static_shape(shape):
        return None
    known = math.prod(dim for dim in shape if dim != -1)
    if -1 not in shape:
        return shape if known == numel else None
    if not numel or numel % known:
        return None
    return tuple(numel // known if dim == -1 else dim for dim in shape)


def _dense(value):
    return (
        is_plain_reshape_source(value) and value.layout == torch.strided
        and all(type(d) is int for d in value.shape)
        and value.is_contiguous() and value.storage_offset() == 0
    )


def materialize_views(gm: fx.GraphModule, placeholders=None) -> None:
    """Normalize proven aliases, leaving copies, dtype views and writes untouched.

    Even _unsafe_view must stay native: it shares data but has its own version
    counter, whereas a regular view propagates in-place updates to that counter.
    """
    placeholders = {} if placeholders is None else placeholders
    changed = False
    for node in gm.graph.nodes:
        if not is_reshape_call(node):
            continue
        bound = _bind_shape(node)
        if bound is None:
            continue
        source, shape, require_view = bound
        if not isinstance(source, fx.Node):
            continue
        value = example_value(source, placeholders)
        output = example_value(node, {})
        if value is None:
            # Direct FX imports can lack tensor metadata on intermediates.
            # Only known dense producers may defer size resolution to Relax.
            if output is not None or not _static_shape(shape) or not source.op.startswith("call_"):
                continue
            modules = dict(gm.named_modules()) if source.op == "call_module" else {}
            if not has_known_dense_result(source, modules):
                continue
        else:
            if not _dense(value):
                continue
            resolved = resolve_view_shape(shape, value.numel())
            if resolved is None:
                continue
            if output is not None and (
                not _dense(output) or output.dtype != value.dtype or output.device != value.device or tuple(output.shape) != resolved
            ):
                continue
        # Preserve -1 and the original layout requirement for re-specialization
        # and native fallback when a later input has different strides.
        node.op, node.target = "call_function", reshape_contiguous
        node.args, node.kwargs = (source, shape), {"require_view": True} if require_view else {}
        changed = True
    if changed:
        gm.graph.lint()
        gm.recompile()
