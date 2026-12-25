"""Indexed reads, segmented sums and concatenation in the unfused graph."""

import torch
from tvm import relax

from ..capabilities.concat import cat_args, concat_reason
from ..errors import UnsupportedGraphError
from ..fx_embedding_bag import BAG_SUM_TARGETS, EmbeddingBagSpec
from ..fx_ops import paired_index_args
from ..ops.embedding_bag import embedding_bag
from ..ops.indexing import gather, validate_pair


def embedding_args(ctx, node):
    spec = EmbeddingBagSpec.bind(node)
    indices, weight, offsets = (ctx.env[arg] for arg in (spec.indices, spec.weight, spec.offsets))
    operands = (indices, weight, offsets)
    if not all(isinstance(getattr(v, "struct_info", None), relax.TensorStructInfo) for v in operands):
        raise UnsupportedGraphError("embedding_bag requires tensor operands")
    spec.validate_tensors(*(v.struct_info for v in operands))
    return indices, offsets, weight, spec.include_last_offset


def bag(ctx, node):
    return ctx.block_builder.emit_te(embedding_bag, *embedding_args(ctx, node), primfunc_name_hint="embedding_bag")


def pair_args(ctx, operands):
    base, first, second = (ctx.env[arg] for arg in operands)
    validate_pair(base.struct_info, first.struct_info, second.struct_info)
    return base, first, second


def getitem(ctx, node):
    index = node.args[1] if len(node.args) > 1 else None
    base = ctx.env[node.args[0]]
    if isinstance(index, int) and not isinstance(index, bool):
        if isinstance(base, (list, tuple)):
            return base[index]
        if isinstance(base, relax.Expr) and isinstance(node.args[0], torch.fx.Node):
            produced = node.args[0].meta.get("example_value", node.args[0].meta.get("val"))
            if isinstance(produced, (tuple, list)):
                if index == 0:
                    return base
                raise UnsupportedGraphError("only the primary output of a multi-output operator is supported")
    operands = paired_index_args(node)
    if operands is None:
        raise UnsupportedGraphError("Unsupported getitem operands")
    return ctx.block_builder.emit_te(gather, *pair_args(ctx, operands), primfunc_name_hint="getitem")


def cat(ctx, node):
    tensors, dim = cat_args(node)
    values = ctx.resolve(tensors)
    reason = concat_reason([value.struct_info for value in values], dim)
    if reason:
        raise UnsupportedGraphError(reason)
    return ctx.block_builder.emit(relax.op.concat(values, axis=dim))


BAGS = tuple(target.__name__ for target in BAG_SUM_TARGETS)
GETITEMS = ("getitem", "paired_index")
CONVERTERS = {
    **dict.fromkeys(BAGS, bag),
    **dict.fromkeys(GETITEMS, getitem),
    "cat": cat,
    "concat": cat,
}
