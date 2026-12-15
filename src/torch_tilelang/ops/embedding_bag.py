"""Canonical sum reductions for individual and horizontally grouped bags."""

from tvm import te, tirx

from ..errors import UnsupportedGraphError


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

    def bag_end(b):
        if include_last:
            return off[b + 1]
        next_start = off[tirx.min(b + 1, batch - 1)]
        return tirx.Select(b + 1 < batch, next_start, tirx.const(total, offset_dtype))

    def compute(b, d):
        start = off[b]
        length = tirx.Cast("int32", bag_end(b) - start)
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
