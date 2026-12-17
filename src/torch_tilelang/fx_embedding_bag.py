"""One FX contract for EmbeddingBag partitioning, projection and lowering."""

from __future__ import annotations

import inspect
import operator
from dataclasses import dataclass

import torch
from torch import fx

from .errors import UnsupportedGraphError
from .fx_reference import record_collapse
from .ops.matching import FLOAT_DTYPES, INDEX_DTYPES


def embedding_bag_sum(indices, weight, offsets, include_last_offset=False, *,
                      source=None, scale_grad_by_freq=False, sparse=False):
    """A single result in Functional operand order. Replay the original overload on fallback."""
    if source is None:
        return torch.nn.functional.embedding_bag(
            indices, weight, offsets, mode="sum", include_last_offset=include_last_offset,
            scale_grad_by_freq=scale_grad_by_freq, sparse=sparse,
        )
    # The public padding overload requires an explicit optional argument.
    padding = {"padding_idx": None} if source is torch.ops.aten.embedding_bag.padding_idx else {}
    return source(
        weight, indices, offsets, scale_grad_by_freq=scale_grad_by_freq, mode=0, sparse=sparse,
        per_sample_weights=None, include_last_offset=include_last_offset, **padding,
    )[0]


def _schema_signature(target):
    return inspect.Signature([
        inspect.Parameter(
            arg.name, inspect.Parameter.KEYWORD_ONLY if arg.kwarg_only else inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=arg.default_value if arg.has_default_value() else inspect.Parameter.empty,
        )
        for arg in target._schema.arguments
    ])


BAG_SUM_TARGETS = (torch.nn.functional.embedding_bag, embedding_bag_sum)
_INTERNAL_BAGS = (torch.ops.aten._embedding_bag.default, torch.ops.aten._embedding_bag_forward_only.default)
ATEN_BAGS = (torch.ops.aten.embedding_bag.default, torch.ops.aten.embedding_bag.padding_idx, *_INTERNAL_BAGS)
_SIGNATURES = {
    **{target: inspect.signature(target) for target in BAG_SUM_TARGETS},
    **{target: _schema_signature(target) for target in ATEN_BAGS},
}
BAG_NAMES = frozenset(target.__name__.split(".", 1)[0] for target in _SIGNATURES)


@dataclass(frozen=True)
class EmbeddingBagSpec:
    """Only represent sums with no padding, weighting or observable weight update."""

    indices: fx.Node
    weight: fx.Node
    offsets: fx.Node
    include_last_offset: bool
    scale_grad_by_freq: bool
    sparse: bool

    @classmethod
    def bind(cls, node: fx.Node) -> EmbeddingBagSpec:
        target = node.target
        try:
            bound = _SIGNATURES[target].bind(*node.args, **node.kwargs)
        except (KeyError, TypeError) as error:
            raise UnsupportedGraphError("unsupported embedding_bag target or arguments") from error
        bound.apply_defaults()
        args = bound.arguments
        if target is embedding_bag_sum:
            if args["source"] is not None and not any(args["source"] is op for op in ATEN_BAGS):
                raise UnsupportedGraphError("unsupported embedding_bag marker source")
        else:
            expected = "sum" if target is torch.nn.functional.embedding_bag else 0
            if type(args["mode"]) is not type(expected) or args["mode"] != expected:
                raise UnsupportedGraphError("embedding_bag requires sum mode")
            if args["per_sample_weights"] is not None or args.get("max_norm") is not None:
                raise UnsupportedGraphError("embedding_bag does not support per_sample_weights or max_norm")
            # Only the internal operators use -1 as the no-padding sentinel.
            # Functional and aten.embedding_bag.padding_idx interpret it as the last row.
            padding = args.get("padding_idx")
            if target in _INTERNAL_BAGS:
                if type(padding) is not int or padding != -1:
                    raise UnsupportedGraphError("internal embedding_bag requires padding_idx=-1")
            elif padding is not None:
                raise UnsupportedGraphError("embedding_bag does not support padding_idx")
        indices = args["input"] if target is torch.nn.functional.embedding_bag else args["indices"]
        operands = (indices, args["weight"], args["offsets"])
        flags = (args["include_last_offset"], args["scale_grad_by_freq"], args["sparse"])
        if not all(isinstance(arg, fx.Node) for arg in operands) or not all(type(flag) is bool for flag in flags):
            raise UnsupportedGraphError("embedding_bag requires three tensor operands and static boolean flags")
        return cls(*operands, *flags)

    def validate_tensors(self, indices, weight, offsets):
        """Check each known tensor role without reading device data."""
        for operand in (indices, offsets):
            if operand is None:
                continue
            if operand.ndim != 1 or str(operand.dtype).removeprefix("torch.") not in INDEX_DTYPES:
                raise UnsupportedGraphError("embedding_bag requires flat int32/int64 indices and offsets")
            if isinstance(operand.shape[0], torch.SymInt):
                raise UnsupportedGraphError("embedding_bag requires static index and offset lengths")
        if weight is not None and (weight.ndim != 2 or str(weight.dtype).removeprefix("torch.") not in FLOAT_DTYPES):
            raise UnsupportedGraphError("embedding_bag requires a 2-D floating point table")
        # Both the TE reduction and the scheduled serial loop use an int32 length.
        if ((indices is not None and not 0 < int(indices.shape[0]) <= 2**31 - 1)
                or (offsets is not None and int(offsets.shape[0]) <= int(self.include_last_offset))):
            raise UnsupportedGraphError("embedding_bag requires at least one bag and 1..INT32_MAX indices")


def _primary_projection(user, producer):
    return (
        user.op == "call_function" and user.target is operator.getitem and not user.kwargs
        and len(user.args) == 2 and user.args[0] is producer
        and type(user.args[1]) is int and user.args[1] == 0
    )


def materialize_embedding_bag_outputs(gm: fx.GraphModule) -> None:
    """Collapse the ATen tuple only when every use is an exact primary projection."""
    graph = gm.graph
    changed = False
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target not in ATEN_BAGS:
            continue
        users = list(node.users)
        if not users or not all(_primary_projection(user, node) for user in users):
            continue
        try:
            spec = EmbeddingBagSpec.bind(node)
        except UnsupportedGraphError:
            continue
        source = node.target
        record_collapse(node, (node, *users), users)
        node.target = embedding_bag_sum
        node.args = (spec.indices, spec.weight, spec.offsets, spec.include_last_offset)
        node.kwargs = dict(source=source, scale_grad_by_freq=spec.scale_grad_by_freq, sparse=spec.sparse)
        node.type = users[0].type
        for key in ("example_value", "val", "tensor_meta"):
            value = node.meta.get(key)
            if isinstance(value, (tuple, list)) and len(value) == 4:
                node.meta[key] = value[0]
        for user in users:
            user.replace_all_uses_with(node)
            graph.erase_node(user)
        changed = True
    if changed:
        graph.lint()
        gm.recompile()
