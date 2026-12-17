"""Prove the storage and consumer constraints for FX view rewrites."""

from __future__ import annotations

import math

import torch
from torch import fx

from .fx_args import bind_exact_args
from .fx_ops import (
    bmm_nt, bmm_read_operands, example_value, function_name, has_known_dense_result,
    is_plain_reshape_source, is_plain_tensor, reshape_contiguous, transpose_contiguous, transpose_view_input,
)
from .fx_reference import record_collapse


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


def reshape_view_args(node: fx.Node, gm: fx.GraphModule, placeholders) -> tuple[fx.Node, tuple[int, ...], bool] | None:
    """Use the same storage proof for the effects gate and the FX rewrite."""
    bound = _bind_shape(node)
    if bound is None:
        return None
    source, shape, _ = bound
    if not isinstance(source, fx.Node):
        return None
    value = example_value(source, placeholders)
    output = example_value(node, {})
    if value is None:
        # Only known dense producers may defer size resolution to Relax.
        if output is not None or not _static_shape(shape) or not source.op.startswith("call_"):
            return None
        modules = dict(gm.named_modules()) if source.op == "call_module" else {}
        return bound if has_known_dense_result(source, modules) else None
    if not _dense(value):
        return None
    resolved = resolve_view_shape(shape, value.numel())
    if resolved is None:
        return None
    if output is not None and (
        not _dense(output) or output.dtype != value.dtype or output.device != value.device or tuple(output.shape) != resolved
    ):
        return None
    return bound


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
        bound = reshape_view_args(node, gm, placeholders)
        if bound is None:
            continue
        source, shape, require_view = bound
        # Preserve -1 and the original layout requirement for re-specialization
        # and native fallback when a later input has different strides.
        node.op, node.target = "call_function", reshape_contiguous
        node.args, node.kwargs = (source, shape), {"require_view": True} if require_view else {}
        changed = True
    if changed:
        gm.graph.lint()
        gm.recompile()


def bmm_transpose_operands(node: fx.Node, placeholders) -> tuple[fx.Node, fx.Node, fx.Node] | None:
    """Prove a rank-three view is read only by the immediately following BMM."""
    source = transpose_view_input(node, rank=3)
    if source is None or len(node.users) != 1 or node.next not in node.users:
        # A copy before an intervening write would capture stale values.
        return None
    # Only BMM admits rank-three operands in the graph backend. In particular,
    # a view used as out= must keep pointing at its original storage.
    operands = bmm_read_operands(node.next)
    if operands is None:
        return None
    lhs, rhs = operands
    if lhs is rhs:  # One FX user can still read the same view twice.
        return None
    value = example_value(source, placeholders)
    if not is_plain_tensor(value) or value.ndim != 3 or value.layout != torch.strided:
        return None
    peer = example_value(lhs if rhs is node else rhs, placeholders)
    if not is_plain_tensor(peer) or peer.ndim != 3 or peer.dtype != value.dtype:
        return None
    if rhs is node and node.next.op == "call_method" and "bmm" in vars(peer):
        return None
    if (any(type(dim) is not int for dim in value.shape) or not value.is_contiguous()
            or value.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        return None
    return source, lhs, rhs


def rewrite_bmm_transposes(gm: fx.GraphModule, placeholders) -> None:
    """Fold the right transpose when possible, otherwise materialize a dense operand."""
    graph = gm.graph
    changed = False
    for node in list(graph.nodes):
        match = bmm_transpose_operands(node, placeholders)
        if match is None:
            continue
        source, lhs, rhs = match
        if rhs is node and example_value(source, placeholders).shape[-1] > 1:
            user = node.next
            record_collapse(user, (node, user), (user,))
            user.meta["folded_transpose"] = node.name
            user.op, user.target, user.args, user.kwargs = "call_function", bmm_nt, (lhs, source), {}
            graph.erase_node(node)
        else:
            value = example_value(node, placeholders)
            if not is_plain_tensor(value) or value.ndim != 3 or value.is_contiguous():
                continue
            try:
                dense = value.contiguous()
            except RuntimeError:
                continue
            node.op, node.target, node.args, node.kwargs = "call_function", transpose_contiguous, (source,), {}
            node.meta["val"] = node.meta["example_value"] = dense
        changed = True
    if changed:
        graph.lint()
        gm.recompile()
