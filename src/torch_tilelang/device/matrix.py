"""Ascend matrix products and bias/activation epilogues."""

from functools import partial
from math import ceil

import tilelang.ascend.language as T

from ..ir import Group, Value
from .vector import parameters


def _tiles(m, n, k, batches, cubes, dtype):
    # Split a sparse output grid along the longer tile axis before assigning
    # multiple output tiles to a core. Cube instructions use 16-wide tiles.
    def extent(x, limit):
        return min(limit, max(16, 1 << (x - 1).bit_length()))

    tm, tn = extent(m, 128), extent(n, 128)
    while batches * ceil(m / tm) * ceil(n / tn) < cubes and max(tm, tn) > 16:
        if tm >= tn:
            tm //= 2
        else:
            tn //= 2
    tk = extent(k, 64 if dtype == "float32" else 128)
    return tm, tn, tk


def emit(group: Group, cores: int, threads=256, width=4):
    product = next(v for v in group.nodes if v.op in ("mm", "bmm"))
    lhs, rhs, *bias_args = product.args
    bias = bias_args[0] if bias_args else None
    separate_add = next((v for v in group.nodes if v.op == "add"), None)
    if separate_add:
        bias = next(v for v in separate_add.args if v is not product)
    relu = group.root.op == "relu"
    dtype = product.spec.dtype
    casts = tuple(v.spec.dtype for v in group.nodes if v.op == "cast")
    transposed = product.attrs[0]
    batched = product.op == "bmm"
    batches = product.spec.shape[0] if batched else 1
    m, n = product.spec.shape[-2:]
    k = lhs.spec.shape[-1]
    ia, ib = group.inputs.index(lhs), group.inputs.index(rhs)
    if isinstance(bias, Value):
        ic = group.inputs.index(bias)

    def indices(b, i, j):
        return (b, i, j) if batched else (i, j)

    def epilogue(args, value, b, i, j):
        # A separate add observes the rounded product. A built-in bias is
        # added to the FP32 accumulator before its first conversion.
        # Eager uses a zero-initialized accumulator for a biased product
        # and for BF16 mm. Other outer products preserve the product sign.
        if k == 1 and (bias_args or (not batched and dtype == "bfloat16")):
            value = T.Select(value == 0, T.float32(0), value)
        if separate_add:
            value = T.cast(T.cast(value, dtype), "float32")
        if isinstance(bias, Value):
            pos = tuple(0 if dim == 1 else idx for dim, idx in zip(bias.spec.shape[::-1], (j, i, b)))
            value += T.cast(args[ic][pos if bias.spec.transpose else pos[::-1]], "float32")
        elif bias is not None:
            value += float(bias)
        if relu:
            value = T.Select(value <= 0, T.float32(0), value)
        # Round the product and every intermediate conversion before widening.
        value = T.cast(value, dtype)
        for target in casts:
            value = T.cast(T.cast(value, "float32"), target)
        return value

    if k == 1:
        size = product.spec.size
        blocks = min(cores, ceil(size / 32))
        threads = min(threads, 32 * ceil(size / (32 * blocks)))

        steps = ceil(size / (threads * blocks))
        index_type = "int64" if steps * threads * blocks > 2**31 else "int32"

        @T.prim_func
        def outer():
            args = parameters(group)
            with T.Kernel(blocks) as bx, T.SimtVF(threads=threads):
                for step in T.serial(steps):
                    index = (T.cast(step, index_type) * blocks + bx) * threads + T.get_thread_binding()
                    if index < size:
                        b, i, j = index // (m * n), index // n % m, index % n
                        x = args[ia][indices(b, i, 0)]
                        y = args[ib][indices(b, j, 0) if transposed else indices(b, 0, j)]
                        value = T.cast(x, "float32") * T.cast(y, "float32")
                        args[-1][indices(b, i, j)] = epilogue(args, value, b, i, j)

        return outer.with_attr("tl.graph_schedule", "outer_product")

    # PTO cannot drain an FP32 accumulator directly into FP16 global memory.
    # Cube can round a single FP32-to-BF16 cast while draining the accumulator.
    convert = bool(casts) and not (dtype == "float32" and casts == ("bfloat16",))
    mixed = bias is not None or relu or dtype == "float16" or convert
    cubes = max(1, cores // 2)
    tm, tn, tk = _tiles(m, n, k, batches, cubes, dtype)
    mt, nt, kt = ceil(m / tm), ceil(n / tn), ceil(k / tk)
    tasks = batches * mt * nt
    blocks = min(tasks, cubes)
    # A partial L0C-to-GM copy does not consume all of the tile's unit flags.
    # Let TileLang schedule full pipeline synchronization in that case.
    unit = 3 if mixed or (m % tm == 0 and n % tn == 0) else 0
    launch = partial(T.MixedKernel, sids=1) if mixed else T.Kernel

    def tile(buf, b, i, j, height, width):
        return buf[indices(b, slice(i, i + height), slice(j, j + width))]

    @T.prim_func
    def gemm():
        args = parameters(group)
        with launch(blocks) as program:
            bx = program[0] if mixed else program
            if dtype == "float32":
                T.set_hf32_mode(None)
            x = T.alloc_l1((tm, tk), dtype)
            y = T.alloc_l1((tn, tk), dtype)
            acc = T.alloc_l0c((tm, tn), "float32")
            if mixed:
                ub = T.alloc_shared((tm, tn), "float32")
            for task in T.Persistent([tasks], blocks, bx):
                b = task // (mt * nt)
                row = task // nt % mt * tm
                col = task % nt * tn
                for step in T.Pipelined(kt, num_stages=2):
                    offset = step * tk
                    T.copy(tile(args[ia], b, row, offset, tm, tk), x)
                    # Use the same N-by-K L1 layout for both physical input
                    # orders, so padding along K uses the inner fractal axis.
                    if transposed:
                        T.copy(tile(args[ib], b, col, offset, tn, tk), y)
                    else:
                        T.copy(tile(args[ib], b, offset, col, tk, tn), y, transpose=True)
                    T.gemm(x, y, acc, transpose_B=True, clear_accum=step == 0, unit_flag_ctrl=T.Select(step == kt - 1, 3, 2) if unit else 0)
                if mixed:
                    T.copy(acc, ub, unit_flag_ctrl=unit)
                    with T.SimtVF(threads=threads):
                        for repeat in T.serial(ceil(tm * tn / threads)):
                            pos = repeat * threads + T.get_thread_binding()
                            u, v = pos // tn, pos % tn
                            i, j = row + u, col + v
                            if u < tm and i < m and j < n:
                                args[-1][indices(b, i, j)] = epilogue(args, ub[u, v], b, i, j)
                else:
                    T.copy(acc, tile(args[-1], b, row, col, tm, tn), unit_flag_ctrl=unit)

    return gemm.with_attr("tl.graph_schedule", "cube_epilogue" if mixed else "cube")
