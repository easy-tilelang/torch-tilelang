"""Find numeric dependencies of address expressions, including aliased writes."""

from __future__ import annotations

import operator
from inspect import isbuiltin
from types import MethodDescriptorType

import torch
from torch import fx
from torch.nn import functional as F

from ..errors import UnsupportedGraphError
from .indexing import ATEN_BAGS
from .layout import TENSOR_TYPES
from .modules import submodule

# Dynamo can represent augmented assignment as a Python function call,
# with no FX edge from its return value to a subsequent read of an alias.
_INPLACE_OPERATORS = (
    operator.iadd,
    operator.isub,
    operator.imul,
    operator.imatmul,
    operator.itruediv,
    operator.ifloordiv,
    operator.imod,
    operator.ipow,
    operator.iand,
    operator.ior,
    operator.ixor,
    operator.ilshift,
    operator.irshift,
    operator.setitem,
)
_INPLACE_METHODS = {f"__{fn.__name__}__" for fn in _INPLACE_OPERATORS}


def _index_inputs(gm, node):
    """Even native lookups must see the exact eager values of computed indices."""

    def arg(i, key):
        return node.args[i] if len(node.args) > i else node.kwargs.get(key)

    target = node.target
    if node.op == "call_module":
        try:
            kind = type(submodule(gm, target))
        except UnsupportedGraphError:
            return ()
        if kind is torch.nn.EmbeddingBag:
            return arg(0, "input"), arg(1, "offsets")
        if kind is torch.nn.Embedding:
            return (arg(0, "input"),)
    if node.op == "call_method":
        if target in ("__getitem__", "__setitem__", "take", "index_put", "index_put_"):
            return (arg(1, "indices"),)
        if target in (
            "index_select",
            "index_copy",
            "index_copy_",
            "index_add",
            "index_add_",
            "gather",
            "scatter",
            "scatter_",
            "scatter_add",
            "scatter_add_",
        ):
            return (arg(2, "index"),)
    if node.op != "call_function":
        return ()
    if target is F.embedding_bag:
        return arg(0, "input"), arg(2, "offsets")
    if target is F.embedding:
        return (arg(0, "input"),)
    if any(target is fn for fn in (torch.embedding_bag, *ATEN_BAGS)):
        return arg(1, "indices"), arg(2, "offsets")
    if any(target is fn for fn in (operator.getitem, operator.setitem, torch.ops.aten.index.Tensor, torch.embedding, torch.take)):
        return (arg(1, "indices"),)
    if any(target is fn for fn in (torch.index_select, torch.index_copy, torch.index_add, torch.gather, torch.scatter, torch.scatter_add)):
        return (arg(2, "index"),)
    return ()


def disjoint_storage(inputs, pairs):
    for i, j in pairs:
        if max(i, j) >= len(inputs) or type(inputs[i]) not in TENSOR_TYPES or type(inputs[j]) not in TENSOR_TYPES:
            return False
        a, b = inputs[i], inputs[j]
        if a.layout != torch.strided or b.layout != torch.strided or torch._C._overlaps(a, b):
            return False
        # Separate imports of one external buffer may have distinct StorageImpls.
        x, y = a.untyped_storage(), b.untyped_storage()
        if x.device == y.device and x.device.type != "meta":
            lo, hi = x.data_ptr(), y.data_ptr()
            if lo < hi + y.nbytes() and hi < lo + x.nbytes():
                return False
    return True


def _writes(node):
    target = node.target
    if node.kwargs.get("out") is not None or node.kwargs.get("inplace", False) is not False:
        return True
    if isinstance(target, torch._ops.OpOverload):
        return target._schema.is_mutable
    if node.op == "call_method":
        name = target
    elif isbuiltin(target) or isinstance(target, (MethodDescriptorType, torch._ops.OpOverloadPacket)):
        if target in _INPLACE_OPERATORS:
            return True
        name = target.__name__
    else:
        return False
    return name in _INPLACE_METHODS or (name.endswith("_") and not name.startswith("__"))


def _may_rebind(node):
    if node.op == "call_method":
        return node.target == "set_" or not hasattr(torch.Tensor, node.target)
    if isinstance(node.target, torch._ops.OpOverload):
        return node.target._schema.is_mutable
    return node.op == "call_module" or not (isbuiltin(node.target) or node.target is torch.einsum)


def _destination(state, node):
    dest = node.kwargs.get("out")
    if dest is None and node.args:
        dest = node.args[0]
    # A cast or reshape may return either its input or a fresh allocation.
    # Treat both as views to avoid specializing on the example tensor.
    while isinstance(dest, fx.Node) and dest.args:
        if (
            dest.target is not operator.getitem
            and dest.target != "unflatten"
            and state.ops.get(dest)
            not in (
                "view",
                "transpose",
                "cast",
                "cast_half",
                "cast_bfloat16",
                "to",
                "type_as",
            )
        ):
            break
        dest = dest.args[0]
    return dest


def protect_indices(state, reasons, inputs, disjoint):
    """Walk backwards. A write matters only if a later address can observe it."""
    seen = set()
    # set_ and opaque native code can invalidate a storage proof mid-graph.
    stable = not any(_may_rebind(n) for n in reasons)
    positions = {n: i for i, n in enumerate(state.gm.graph.find_nodes(op="placeholder"))}

    def independent(node):
        dest = _destination(state, node)
        if not isinstance(dest, fx.Node) or dest in seen:
            return False
        if state.ops.get(dest) in ("add", "sub", "mul", "div", "square", "mm", "bmm", "linear"):
            # Functional arithmetic produces new storage. A view of this result
            # in an address expression would have put its owner in seen.
            return True
        if dest not in positions or disjoint is None or any(n.op in ("get_attr", "call_module") for n in seen):
            return False
        pairs = {(positions[dest], positions[n]) for n in seen if n in positions}
        if not pairs or not disjoint_storage(inputs, pairs):
            return False
        disjoint.update(pairs)
        return True

    for use in reversed(reasons):
        work = []
        fx.map_arg(_index_inputs(state.gm, use), work.append)
        if seen and _writes(use) and (not stable or not independent(use)):
            work.append(use)
        while work:
            node = work.pop()
            if node in seen:
                continue
            seen.add(node)
            if node not in reasons:
                continue
            op = state.ops.get(node)
            if op != "view":
                reasons[node] = "Torch precision required for computed indices or offsets"
            if op in ("type_as", "to") and node.args and isinstance(node.args[0], fx.Node):
                work.append(node.args[0])
            elif op != "dtype" or node.args[1:] != ("dtype",):
                work.extend(node.all_input_nodes)
