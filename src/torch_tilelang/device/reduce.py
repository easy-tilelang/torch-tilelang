"""Row and column reductions with FP32 accumulation and fused maps."""

from math import ceil, prod

import tilelang.ascend.language as T

from ..ir import Group
from ..planning import REDUCE
from . import vector


def _read(data, src, offset, width):
    return tuple(T.cast(x, "float32") for x in vector.evaluate(data, src, offset, width, reduce=True))


def _finish(group, data, outputs, reduction, offset, values):
    # Even within one launch a consumer sees its producer's rounded result.
    rounded = tuple(T.cast(x, reduction.spec.dtype) for x in values)
    result = vector.evaluate(data, group.root, offset, len(rounded), replacements={reduction: rounded})
    vector.store(outputs[group.root], offset, result)


def _combine(a, b, op):
    if op == "amax":
        # Scalar max can discard NaNs on one target. The warp primitive
        # propagates NaNs, so keep them alive through the per-lane fold.
        return T.Select(vector.isnan(a), a, T.Select(vector.isnan(b), b, T.max(a, b)))
    if op == "softmax":
        return T.max(a, b)
    return a + b


def _mean(total, node, extent):
    # SIMT division can flush subnormal FP32 results. Scale middle-axis
    # sums by the static reciprocal, even when one column uses the row kernel.
    if node.spec.dtype == "float32" and node.attrs[0] != len(node.args[0].spec.shape) - 1:
        return total * (1.0 / extent)
    return total / extent


def short_sum(values, contiguous):
    """Mirror the adjacent and strided trees for sums of at most eight terms."""
    n = len(values)
    while len(values) > 1:
        if contiguous:
            left, right = values[::2], values[1::2]
        else:
            split = 1 << ((len(values) - 1).bit_length() - 1)
            left, right = values[:split], values[split:]
        values = tuple(a + b for a, b in zip(left, right)) + left[len(right) :]
    result = values[0]
    # An incomplete contiguous group contains positive zero padding.
    if contiguous and 1 < n < 8:
        return T.Select(result == 0.0, T.float32(0), result)
    return result


def _short(data, src, base, extent, cols, width):
    inputs = [_read(data, src, base + k * cols, width) for k in range(extent)]
    return tuple(short_sum(group, cols == 1) for group in zip(*inputs))


def _columns(group, node, extent, cols, cores, threads, width):
    """Assign adjacent output columns to neighboring lanes."""
    src = node.args[0]
    op = node.op
    if cols % width:
        width = 1
    tasks = src.spec.size // extent // width
    blocks = min(cores, ceil(tasks / 32))
    threads = min(threads, 32 * ceil(tasks / (32 * blocks)))
    rounds = ceil(tasks / (threads * blocks))
    loop = T.unroll if extent <= 8 else T.serial
    summing = op in ("sum", "mean")
    short = summing and extent <= 8
    # Small strided FP32 reductions preserve the sign of an all-negative-zero
    # column. Start with its first term, reserving +0 for longer streamed sums.
    first_term = src.spec.dtype == "float32" and cols > 1 and extent <= 32
    start = 0 if summing and not first_term else 1
    lanes = tuple(range(width))

    @T.prim_func
    def columns():
        data, outputs = vector.buffers(group)
        with T.Kernel(blocks) as block, T.SimtVF(threads=threads):
            for i in T.serial(rounds):
                step = vector.step_index(i, rounds * blocks * threads * width * extent)
                item = (step * blocks + block) * threads + T.get_thread_binding()
                if item < tasks:
                    dst = item * width
                    base = dst // cols * extent * cols + dst % cols
                    acc = T.alloc_local((width,), "float32")
                    if short:
                        initial = _short(data, src, base, extent, cols, width)
                    elif start == 0:
                        initial = (T.float32(0),) * width
                    else:
                        initial = _read(data, src, base, width)
                    for j in lanes:
                        acc[j] = initial[j]
                    if extent > 1 and not short:
                        for k in loop(extent - start):
                            xs = _read(data, src, base + (k + start) * cols, width)
                            for j in lanes:
                                acc[j] = _combine(acc[j], xs[j], op)
                    if op == "softmax":
                        sums = T.alloc_local((width,), "float32")
                        for j in lanes:
                            sums[j] = 0.0
                        for k in loop(extent):
                            xs = _read(data, src, base + k * cols, width)
                            for j in lanes:
                                sums[j] += T.exp(xs[j] - acc[j])
                        for k in loop(extent):
                            offset = base + k * cols
                            xs = _read(data, src, offset, width)
                            _finish(group, data, outputs, node, offset, tuple(T.exp(x - acc[j]) / sums[j] for j, x in enumerate(xs)))
                    else:
                        if op == "mean" and extent != 1:
                            for j in lanes:
                                acc[j] = _mean(acc[j], node, extent)
                        _finish(group, data, outputs, node, dst, tuple(acc[j] for j in range(width)))

    return vector.schedule(columns, "column_reduce", width)


def _rows(group, node, extent, cores, threads, width):
    """Reduce a row per warp. Cache short rows in registers for normalization."""
    src = node.args[0]
    op = node.op
    rows = src.spec.size // extent
    if extent % width or extent < 32 * width:
        width = 1
    blocks = min(cores, rows)
    warps = min(max(1, threads // 32), ceil(rows / blocks))
    rounds = ceil(rows / (blocks * warps))
    steps = ceil(extent / (32 * width))
    padded = max(extent * rows, (rows - 1) * extent + steps * 32 * width)
    maximum = op in ("amax", "softmax")
    normalize = op in ("rms_norm", "softmax")
    expand = node.spec.size != group.root.spec.size
    cache = normalize and steps * width <= 32
    loop = T.unroll if cache else T.serial
    lanes = tuple(range(width))
    warp_reduce = T.warp_reduce_max if maximum else T.warp_reduce_sum
    weight = node.args[1] if op == "rms_norm" and len(node.args) > 1 else None

    @T.prim_func
    def rows_kernel():
        data, outputs = vector.buffers(group)
        with T.Kernel(blocks) as block, T.SimtVF(threads=warps * 32):
            tx = T.get_thread_binding()
            for i in T.serial(rounds):
                step = vector.step_index(i, rounds * blocks * warps * extent)
                row = (step * blocks + block) * warps + tx // 32
                if row < rows:
                    base = row * extent
                    acc = T.alloc_local((1,), "float32")
                    if cache:
                        saved = T.alloc_local((steps, width), "float32")
                    acc[0] = T.float32(-float("inf")) if maximum else T.float32(0)
                    for k in loop(steps):
                        col = (vector.step_index(k, padded) * 32 + tx % 32) * width
                        if col < extent:
                            xs = _read(data, src, base + col, width)
                            for j in lanes:
                                x = xs[j]
                                if cache:
                                    saved[k, j] = x
                                acc[0] = _combine(acc[0], x * x if op == "rms_norm" else x, op)
                    acc[0] = warp_reduce(acc[0])
                    if op == "softmax":
                        total = T.alloc_local((1,), "float32")
                        total[0] = 0.0
                        for k in loop(steps):
                            col = (vector.step_index(k, padded) * 32 + tx % 32) * width
                            if col < extent:
                                xs = tuple(saved[k, j] for j in range(width)) if cache else _read(data, src, base + col, width)
                                for j in lanes:
                                    e = T.exp(xs[j] - acc[0])
                                    total[0] += e
                                    if cache:
                                        saved[k, j] = e
                        total[0] = T.warp_reduce_sum(total[0])
                    if op == "rms_norm":
                        acc[0] = T.rsqrt(acc[0] / extent + node.attrs[0])
                    if normalize:
                        for k in loop(steps):
                            col = (vector.step_index(k, padded) * 32 + tx % 32) * width
                            if col < extent:
                                xs = tuple(saved[k, j] for j in range(width)) if cache else _read(data, src, base + col, width)
                                if op == "softmax":
                                    ys = tuple((x if cache else T.exp(x - acc[0])) / total[0] for x in xs)
                                elif weight is None:
                                    ys = tuple(x * acc[0] for x in xs)
                                else:
                                    ws = _read(data, weight, col, width)
                                    ys = tuple(x * acc[0] * w for x, w in zip(xs, ws))
                                _finish(group, data, outputs, node, base + col, ys)
                    elif expand:
                        result = _mean(acc[0], node, extent) if op == "mean" else acc[0]
                        for k in T.serial(steps):
                            col = (vector.step_index(k, padded) * 32 + tx % 32) * width
                            if col < extent:
                                _finish(group, data, outputs, node, base + col, (result,) * width)
                    else:
                        if tx % 32 == 0:
                            result = _mean(acc[0], node, extent) if op == "mean" else acc[0]
                            _finish(group, data, outputs, node, row, (result,))

    return vector.schedule(rows_kernel, "row_reduce", width)


def emit(group: Group, cores, threads=256, width=4):
    (node,) = (v for v in group.nodes if v.op in REDUCE)
    shape = node.args[0].spec.shape
    axis = len(shape) - 1 if node.op == "rms_norm" else node.attrs[0]
    extent, cols = shape[axis], prod(shape[axis + 1 :])
    width = vector.vector_width(group, width, count=prod(shape))
    expand = node.spec.size != group.root.spec.size
    if expand and (axis != len(shape) - 1 or not node.attrs[1] or group.root.spec.shape != shape):
        raise ValueError("reduction must broadcast along its original row")
    if cols != 1 or (extent <= 8 and node.op in ("sum", "mean") and not expand) or (extent == 1 and node.op == "amax"):
        return _columns(group, node, extent, cols, cores, threads, width)
    return _rows(group, node, extent, cores, threads, width)
