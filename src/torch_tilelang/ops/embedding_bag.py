"""Canonical sum reductions for individual and horizontally grouped bags."""

from tvm import te, tirx

from ..errors import UnsupportedGraphError
from .matching import FLOAT_DTYPES, INDEX_DTYPES, match_buffers, matches_te


def bag_end(offsets, row, batch, total):
    # Ascend sum consumes the entire vector. An explicit terminal offset
    # determines the number of bags, even when it is smaller than total.
    next_start = offsets[tirx.min(row + 1, batch - 1)]
    return tirx.Select(row + 1 < batch, next_start, tirx.const(total, offsets.dtype))


def embedding_bag(idx, off, table, include_last, *, name="embedding_bag"):
    ind_shape = [int(dim) for dim in idx.shape]
    off_shape = [int(dim) for dim in off.shape]
    w_shape = [int(dim) for dim in table.shape]
    if len(ind_shape) != 1 or len(off_shape) != 1 or len(w_shape) != 2:
        raise UnsupportedGraphError("embedding_bag requires flat indices, offsets and a 2-D table")
    total = ind_shape[0]
    batch = off_shape[0] - (1 if include_last else 0)
    if batch <= 0 or total <= 0:
        raise UnsupportedGraphError("embedding_bag requires at least one bag and one index")
    dim = w_shape[-1]
    offset_dtype = str(off.dtype)
    table_dtype = str(table.dtype)

    # Lengths are read from offsets at runtime, so the reduction uses a
    # static upper bound plus a per-row mask. The dedicated schedule
    # rebuilds this as a dynamic-length serial loop.
    k = te.reduce_axis((0, total), "k")

    def compute(b, d):
        start = off[b]
        length = tirx.Cast("int32", bag_end(off, b, batch, total) - start)
        position = tirx.min(start + tirx.Cast(offset_dtype, k), tirx.const(total - 1, offset_dtype))
        value = table[idx[position], d].astype("float32")
        return te.sum(tirx.Select(k < length, value, tirx.const(0, "float32")), axis=k)

    # Round only the completed bag, even when the table is FP16 or BF16.
    if table_dtype == "float32":
        return te.compute((batch, dim), compute, name=name)
    sums = te.compute((batch, dim), compute, name=f"{name}_sum")
    return te.compute(sums.shape, lambda b, d: sums[b, d].astype(table_dtype), name=name)


def grouped_embedding_bag(*operands):
    # Packed ABI shape checks identify buffers by name.
    return [
        embedding_bag(*operands[i:i + 3], False, name=f"embedding_bag_{i // 3}")
        for i in range(0, len(operands), 3)
    ]


_INDICES = (1, INDEX_DTYPES)
_TABLE = (2, FLOAT_DTYPES)


def match_embedding_bag(func):
    """Verify the full reduction before binding guards or rebuilding its loop."""
    buffers = match_buffers(func, _INDICES, _INDICES, _TABLE, _TABLE)
    if buffers is None:
        return None
    indices, offsets, _, output = buffers
    extra = int(offsets.shape[0]) - int(output.shape[0])
    if extra not in (0, 1) or int(indices.shape[0]) > 2**31 - 1:
        return None
    return buffers if matches_te(func, lambda idx, off, table: embedding_bag(idx, off, table, bool(extra))) else None


def match_grouped_bags(func):
    marker = func.attrs.get("tl.bag_group") if func.attrs is not None else None
    if not isinstance(marker, (int, tirx.IntImm)):
        return None
    count = int(marker)
    if count < 2 or len(func.params) != 4 * count:
        return None
    signature = (_INDICES, _INDICES, _TABLE) * count + (_TABLE,) * count
    buffers = match_buffers(func, *signature)
    if buffers is None or any(int(idx.shape[0]) > 2**31 - 1 for idx in buffers[:-count:3]):
        return None
    return buffers if matches_te(func, grouped_embedding_bag, num_outputs=count) else None
