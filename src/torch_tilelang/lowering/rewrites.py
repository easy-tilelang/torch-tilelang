"""Optional FX dataflow rewrites. All matching state belongs to one import."""

from functools import partial

from tvm import relax

from ..debug import record
from ..fx_embedding_bag import BAG_SUM_TARGETS
from ..fx_ops import bmm_nt, paired_index_args
from ..fx_views import bmm_transpose_operands
from ..horizontal import HorizontalGroups, HorizontalRule
from ..ops import normalization
from ..ops.embedding_bag import grouped_embedding_bag
from ..ops.indexing import indexed_dot
from .elementwise import DIVISIONS
from .indexing import BAGS, GETITEMS, embedding_args, pair_args

BAG_RULE = HorizontalRule(BAG_SUM_TARGETS)


def _group_bags(groups, ctx, node):
    def match(current):
        indices, offsets, weight, last = embedding_args(ctx, current)
        if last or weight.struct_info.dtype != "float32":
            return None
        return indices, offsets, weight

    def emit(entries):
        packed = ctx.block_builder.emit_te(
            grouped_embedding_bag, *(v for entry in entries for v in entry),
            primfunc_name_hint="grouped_embedding_bag", primfunc_attrs={"tl.bag_group": len(entries)},
        )
        return [ctx.block_builder.emit(relax.TupleGetItem(packed, i)) for i in range(len(entries))]

    return groups.lower(node, ctx.env, BAG_RULE, match, emit)


def _indexed_products(gm, inputs):
    """Recognize both partition markers and the equivalent source FX dataflow."""
    products = {}
    for node in gm.graph.nodes:
        operands = paired_index_args(node)
        if operands is None or len(operands[0].users) != 1:
            continue
        product = operands[0]
        if product.target is bmm_nt:
            products[node] = product.args
        else:
            # The standalone importer sees the original transpose. Reuse the
            # backend's view proof without changing the graph or copying data.
            match = bmm_transpose_operands(product.prev, inputs)
            if match is not None and match[2] is product.prev:
                source, lhs, _ = match
                products[node] = lhs, source
    return products


def _indexed_dot(products, ctx, node):
    if node not in products:
        return None
    operands = paired_index_args(node)
    x, y = (ctx.env[arg] for arg in products[node])
    base, first, second = pair_args(ctx, operands)
    _, rows, cols = map(int, base.struct_info.shape.values)
    width = int(x.struct_info.shape.values[-1])
    if base.struct_info.dtype != "float32" or not 2 <= width <= 32 or int(first.struct_info.shape[0]) > rows * cols:
        return None
    result = ctx.block_builder.emit_te(
        indexed_dot, x, y, first, second, primfunc_name_hint="indexed_dot", primfunc_attrs={"tl.indexed_dot": 1},
    )
    record("merge", result, operands[0], node)
    return result


def _normalize(matcher, ctx, node):
    group = matcher.consume(node, ctx.env)
    if not group:
        return None
    result = normalization.lower_chain(group, ctx.env[group[0].source], ctx.block_builder)
    if result is not None:
        record("merge", result, *(n for step in group for n in (step.total, step.offset, step.result)))
    return result


def converters(gm, inputs, *, fuse_bags, fuse_gather, fuse_normalization, horizontal_capacity):
    """Map the terminal call of each enabled pattern to its optional lowering."""
    groups = HorizontalGroups(horizontal_capacity)
    rules = {}
    if fuse_bags:
        rules.update(dict.fromkeys(BAGS, partial(_group_bags, groups)))
    if fuse_gather:
        rules.update(dict.fromkeys(GETITEMS, partial(_indexed_dot, _indexed_products(gm, inputs))))
    if fuse_normalization:
        rules.update(dict.fromkeys(DIVISIONS, partial(_normalize, normalization.ChainMatcher())))
    return rules
