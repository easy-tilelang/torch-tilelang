"""Row and column reductions with FP32 accumulation and fused maps."""

from functools import lru_cache
from math import ceil, prod

import tilelang.ascend.language as T
import torch

from ..errors import UnsupportedGraphError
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
    """Mirror the adjacent and strided addition trees for small reductions."""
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


def _short(data, src, base, extent, cols, width, maximum=None):
    inputs = [_read(data, src, base + k * cols, width) for k in range(extent)]
    if maximum is not None:
        inputs = [tuple(T.exp(x - maximum[j]) for j, x in enumerate(row)) for row in inputs]
    return tuple(short_sum(group, cols == 1) for group in zip(*inputs))


_CHUNK = 16384
_COLUMN_GROUP = 16
_COLUMN_STEPS = 1024
_COLUMN_TILE = 16


def _column_sum(node):
    if node.op not in ("sum", "mean") or node.args[0].spec.dtype != "float32":
        return None
    shape = node.args[0].spec.shape
    axis, keepdim = node.attrs
    if axis == len(shape) - 2 and shape[-1] > 1 and shape[axis] == 2 * _COLUMN_GROUP:
        return node.op, shape, axis, keepdim


@lru_cache(maxsize=128)
def _column_span(key, device):
    """Identify which pairings precede cancellation in the native reduction."""
    op, shape, axis, keepdim = key
    # Only the 32-row boundary has two supported short trees. A sub-ulp
    # contribution vanishes if folded into a unit before the units cancel.
    probe = torch.zeros(shape, dtype=torch.float32, device=device)
    probe.select(axis, 0).fill_(1)
    probe.select(axis, 1).fill_(-1)
    probe.select(axis, _COLUMN_GROUP).fill_(torch.finfo(torch.float32).eps / 8)
    reduced = getattr(torch, op)(probe, axis, keepdim=keepdim)
    low, high = torch.stack(torch.aminmax(reduced)).tolist()
    if low != high:
        return None
    return _COLUMN_GROUP if low else 2 * _COLUMN_GROUP


def column_spans(nodes, device):
    """Resolve layout-dependent FP32 pairing before building any candidates."""
    spans = {}
    for node in nodes:
        key = _column_sum(node)
        if key is None or key in spans:
            continue
        if device is None or device.type != "npu":
            raise UnsupportedGraphError("Layout-dependent FP32 column reduction requires an NPU example input")
        try:
            span = _column_span(key, device)
        except torch.OutOfMemoryError as exc:
            raise UnsupportedGraphError("Insufficient memory to verify FP32 column reduction order") from exc
        if span is None:
            raise UnsupportedGraphError("FP32 column reduction uses different addition orders within the same layout")
        spans[key] = span
    return tuple(spans.items())


def _column_tile(extent, cols, threads):
    """Return rows per lane and cooperating lanes per contiguous group."""
    rows, lanes = _COLUMN_GROUP, 1
    # A warp of four-wide loads already covers 128 columns. Keep those
    # groups lane-local. For narrower columns share a strided tree across
    # up to eight lanes, retaining at least 16 independent groups.
    if cols < 32 * 4:
        while lanes < 8 and 2 * lanes * rows * 16 <= extent and extent % (2 * lanes * rows) == 0:
            lanes *= 2
    # With less than one warp of outputs, amortize cross-warp reductions
    # by extending a full tile. Incomplete groups always use one lane.
    if cols < 32:
        while 2 * rows * threads <= min(extent, _CHUNK) and extent % (2 * lanes * rows) == 0:
            rows *= 2
    return rows, lanes


def _lane_offset(lane, stride):
    # Reverse the bits within a group so adjacent lanes complete the
    # high-stride pairs before combining neighboring rows.
    offset = 0
    while stride > 1:
        offset = offset * 2 + lane % 2
        lane = lane // 2
        stride //= 2
    return offset


def _tiled_columns(group, node, extent, cols, cores, lanes, lane_rows, stride):
    """Coalesce adjacent columns without changing the addition tree for each output."""
    src = node.args[0]
    tile = _COLUMN_TILE
    tasks = src.spec.size // extent // tile
    rounds = ceil(tasks / cores)
    span = lane_rows * stride
    groups, tail = divmod(extent, lane_rows)
    # One thread per partial sum in the final reduction. The shared tile
    # transposes the work from adjacent loads to consecutive lanes per column.
    parallel_cols = 512 // lanes

    @T.prim_func
    def tiled():
        data, outputs = vector.buffers(group)
        with T.Kernel(cores) as block:
            scratch = T.alloc_shared((lanes, tile), "float32")
            with T.SimtVF(threads=lanes * parallel_cols):
                for step in T.serial(rounds):
                    item = vector.step_index(step, rounds * cores * tile * extent) * cores + block
                    if item < tasks:
                        dst = item * tile
                        for j, c in T.Parallel(lanes, tile // 2, coalesced_width=T.int32(1)):
                            # A tile may straddle batches, but each pair stays in one row.
                            col = dst + c * 2
                            base = col // cols * extent * cols + col % cols
                            if j < groups:
                                row = j // stride * span + _lane_offset(j, stride)
                                xs = _short(data, src, base + row * cols, lane_rows, cols * stride, 2)
                                for k in (0, 1):
                                    scratch[j, c * 2 + k] = xs[k]
                            elif tail and j == groups:
                                last = _short(data, src, base + groups * lane_rows * cols, tail, cols, 2)
                                for k in (0, 1):
                                    scratch[j, c * 2 + k] = last[k]
                            else:
                                for k in (0, 1):
                                    scratch[j, c * 2 + k] = T.float32(0)
                        for start in T.serial(tile // parallel_cols):
                            part = T.alloc_fragment((parallel_cols, lanes), "float32")
                            total = T.alloc_fragment((parallel_cols,), "float32")
                            for c, j in T.Parallel(parallel_cols, lanes, coalesced_width=T.int32(1)):
                                part[c, j] = scratch[j, start * parallel_cols + c]
                            T.reduce_sum(part, total, dim=1)
                            for c in T.Parallel(parallel_cols):
                                result = _mean(total[c], node, extent) if node.op == "mean" else total[c]
                                _finish(group, data, outputs, node, dst + start * parallel_cols + c, (result,))

    return vector.schedule(tiled, "column_reduce", 2)


def _row_sum_width(group, node, extent, cols, width):
    # Preserve the scalar reducer's assignment of up to eight adjacent
    # bytes per lane. A fused cast still reads its input's storage type.
    if cols != 1 or node.op not in ("sum", "mean") or extent % 2:
        return 1
    src = node.args[0]
    if src not in group.inputs and src.op == "cast":
        src = src.args[0]
    if src not in group.inputs:
        return 1
    lanes = 2 if src.spec.dtype == "float32" or extent % 4 else 4
    return lanes if width >= lanes else 1


@T.macro
def _row_sum_step(data, src, offset, count, width, total):
    # Pack only the loads. Keep the original order of the FP32 additions.
    partial = T.alloc_reducer((1,), "float32", op="sum")
    T.reducer_init(partial, total[0])
    for j in T.Parallel(count // width, coalesced_width=T.int32(1)):
        xs = _read(data, src, offset + j * width, width)
        for k in tuple(range(width)):
            T.reducer_update(partial[0], xs[k])
    T.finalize_reducer(partial, total)


def _chunked(group, node, extent, cols, cores, threads, width):
    """Accumulate bounded FP32 partial sums in parallel, then combine the chunks."""
    src = node.args[0]
    tasks = src.spec.size // extent
    blocks = min(cores, tasks)
    rounds = ceil(tasks / blocks)
    # Keep each column's partial sums local to consecutive groups. One
    # reduction round covers at most one group of rows per lane, so lanes
    # never fold distant groups into a partial before finishing its tree.
    column_sum = cols > 1 and node.op in ("sum", "mean")
    lane_rows, stride = _column_tile(extent, cols, threads) if column_sum else (1, 1)
    span = stride * lane_rows
    chunk = min(extent, threads * lane_rows if column_sum else _CHUNK)
    chunks = ceil(extent / chunk)
    groups = ceil(chunk / lane_rows)
    tail = extent % lane_rows
    threads = min(threads, max(32, 1 << (groups - 1).bit_length()))
    if (
        column_sum
        and cols >= 32
        and cols % 2 == 0
        and width >= 2
        and chunks == 1
        and threads in (128, 256)
        and tasks >= cores * _COLUMN_TILE
        and tasks % _COLUMN_TILE == 0
    ):
        return _tiled_columns(group, node, extent, cols, cores, threads, lane_rows, stride)
    softmax = node.op == "softmax"
    rms = node.op == "rms_norm"
    weight = node.args[1] if rms and len(node.args) > 1 else None
    expand = node.spec.size != group.root.spec.size
    row_width = _row_sum_width(group, node, extent, cols, width)
    full_chunks, remaining = divmod(extent, chunk)
    padded = rounds * blocks * extent + (chunks * chunk - extent) * cols
    # Rounding the final chunk can bring the loop domain up to 2**31.
    step_dtype = "uint32" if chunks * chunk * cols >= 2**31 else "int32"

    @T.prim_func
    def chunked():
        data, outputs = vector.buffers(group)
        with T.Kernel(blocks) as block:
            for i in T.serial(rounds):
                dst = vector.step_index(i, padded) * blocks + block
                if dst < tasks:
                    base = dst // cols * extent * cols + dst % cols
                    with T.SimtVF(threads=threads):
                        if softmax:
                            peak = T.alloc_reducer((1,), "float32", op="max")
                            maximum = T.alloc_fragment((1,), "float32")
                            T.reducer_init(peak)
                            for step in T.serial(chunks):
                                for j in T.Parallel(chunk):
                                    row = T.Cast(step_dtype, step) * chunk + j
                                    if row < extent:
                                        x = _read(data, src, base + row * cols, 1)[0]
                                        T.reducer_update(peak[0], x)
                            T.finalize_reducer(peak, maximum)
                        total = T.alloc_fragment((1,), "float32")
                        for j in T.Parallel(1):
                            total[j] = T.float32(0)
                        if row_width > 1:
                            for step in T.serial(full_chunks):
                                _row_sum_step(data, src, base + step * chunk, chunk, row_width, total)
                            if remaining:
                                _row_sum_step(data, src, base + (extent - remaining), remaining, row_width, total)
                        else:
                            partial = T.alloc_reducer((1,), "float32", op="sum")
                            for step in T.serial(chunks):
                                T.reducer_init(partial, total[0])
                                for j in T.Parallel(groups):
                                    row = T.Cast(step_dtype, step) * chunk + j // stride * span
                                    if row + (span - 1) < extent:
                                        x = _short(data, src, base + (row + _lane_offset(j, stride)) * cols, lane_rows, cols * stride, 1)[0]
                                        term = T.exp(x - maximum[0]) if softmax else x * x if rms else x
                                        T.reducer_update(partial[0], term)
                                    if tail and row == extent - tail:
                                        last = _short(data, src, base + row * cols, tail, cols, 1)[0]
                                        T.reducer_update(partial[0], last)
                                T.finalize_reducer(partial, total)
                        if softmax or rms or expand:
                            for step in T.serial(chunks):
                                for j in T.Parallel(chunk):
                                    row = T.Cast(step_dtype, step) * chunk + j
                                    if row < extent:
                                        pos = base + row * cols
                                        if softmax:
                                            x = _read(data, src, pos, 1)[0]
                                            result = T.exp(x - maximum[0]) / total[0]
                                        elif rms:
                                            x = _read(data, src, pos, 1)[0]
                                            scale = T.rsqrt(total[0] / extent + node.attrs[0])
                                            result = x * scale if weight is None else x * scale * _read(data, weight, row, 1)[0]
                                        else:
                                            result = _mean(total[0], node, extent) if node.op == "mean" else total[0]
                                        _finish(group, data, outputs, node, pos, (result,))
                        else:
                            for j in T.Parallel(1):
                                result = _mean(total[j], node, extent) if node.op == "mean" else total[j]
                                _finish(group, data, outputs, node, dst, (result,))

    return vector.schedule(chunked, "column_reduce" if cols > 1 else "row_reduce", row_width)


@T.macro
def _column_partials(data, src, base, extent, cols, width, total, maximum, threads):
    # Bound consecutive additions at both levels. Only the last group
    # may be incomplete, and no load may cross the end of the column.
    groups = extent // _COLUMN_GROUP
    tail = extent % _COLUMN_GROUP
    lanes = tuple(range(width))
    partial = T.alloc_local((width,), "float32")
    if threads == 32:
        # With only one warp, keep the inner loop free of partial-sum
        # boundaries. Other warps cannot hide their cost in this layout.
        for block in T.serial(ceil(groups / _COLUMN_GROUP)):
            for j in lanes:
                partial[j] = T.float32(-0.0)
            for inner in T.serial(_COLUMN_GROUP):
                group = block * _COLUMN_GROUP + inner
                if group < groups:
                    xs = _short(data, src, base + group * _COLUMN_GROUP * cols, _COLUMN_GROUP, cols, width, maximum)
                    for j in lanes:
                        partial[j] += xs[j]
            for j in lanes:
                total[j] += partial[j]
    else:
        for j in lanes:
            partial[j] = T.float32(-0.0)
        for group in T.serial(groups):
            xs = _short(data, src, base + group * _COLUMN_GROUP * cols, _COLUMN_GROUP, cols, width, maximum)
            for j in lanes:
                partial[j] += xs[j]
            if group % _COLUMN_GROUP == _COLUMN_GROUP - 1 or group == groups - 1:
                for j in lanes:
                    total[j] += partial[j]
                    partial[j] = T.float32(-0.0)
    if tail:
        xs = _short(data, src, base + groups * _COLUMN_GROUP * cols, tail, cols, width, maximum)
        for j in lanes:
            total[j] += xs[j]


def _columns(group, node, extent, cols, cores, threads, width, span):
    """Assign adjacent output columns to neighboring lanes."""
    src = node.args[0]
    op = node.op
    summing = op in ("sum", "mean")
    short = summing and (extent <= 8 or (src.spec.dtype == "float32" and (extent < 2 * _COLUMN_GROUP or extent == span)))
    # The unrolled tree keeps several rows live at once. Limit register
    # pressure while retaining vector loads for adjacent columns.
    if (short and extent > 8) or span > 1:
        width = min(width, 2)
    if cols % width:
        width = 1
    tasks = src.spec.size // extent // width
    blocks = min(cores, ceil(tasks / 32))
    threads = min(threads, 32 * ceil(tasks / (32 * blocks)))
    rounds = ceil(tasks / (threads * blocks))
    groups, tail = divmod(extent, span)
    loop = T.unroll if groups <= 8 else T.serial
    start = 0 if summing else 1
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
                    elif span > 1 and not tail:
                        # Only a complete tree can retain an all-negative-zero column.
                        initial = (T.float32(-0.0),) * width
                    elif start == 0:
                        initial = (T.float32(0),) * width
                    else:
                        initial = _read(data, src, base, width)
                    for j in lanes:
                        acc[j] = initial[j]
                    if summing and extent > _COLUMN_STEPS:
                        _column_partials(data, src, base, extent, cols, width, acc, None, threads)
                    elif extent > 1 and not short:
                        for k in loop(groups - start):
                            xs = _short(data, src, base + (k + start) * span * cols, span, cols, width)
                            for j in lanes:
                                acc[j] = _combine(acc[j], xs[j], op)
                    if op == "softmax":
                        sums = T.alloc_local((width,), "float32")
                        for j in lanes:
                            sums[j] = 0.0
                        if extent > _COLUMN_STEPS:
                            _column_partials(data, src, base, extent, cols, width, sums, acc, threads)
                        else:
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


def emit(group: Group, cores, threads=256, width=4, *, column_spans=()):
    (node,) = (v for v in group.nodes if v.op in REDUCE)
    shape = node.args[0].spec.shape
    axis = len(shape) - 1 if node.op == "rms_norm" else node.attrs[0]
    extent, cols = shape[axis], prod(shape[axis + 1 :])
    width = vector.vector_width(group, width, count=prod(shape))
    expand = node.spec.size != group.root.spec.size
    if expand and (axis != len(shape) - 1 or not node.attrs[1] or group.root.spec.shape != shape):
        raise ValueError("reduction must broadcast along its original row")
    # Output parallelism and reduction length are separate constraints.
    # Adjacent columns keep wide loads coalesced for every input dtype.
    # Require a full warp of loads along the last axis and enough work
    # to occupy at least one quarter of the cores with packed sums.
    wide = cols >= 32 * width and prod(shape) // extent >= cores * 8 * min(width, 2)
    if node.op != "amax" and extent > (_CHUNK if cols == 1 or wide else _COLUMN_STEPS):
        return _chunked(group, node, extent, cols, cores, threads, width)
    key = _column_sum(node)
    span = dict(column_spans).get(key, _COLUMN_GROUP) if key else 1
    if wide and extent > _COLUMN_STEPS and node.op in ("sum", "mean"):
        span = _COLUMN_GROUP
    if cols != 1 or (extent <= 8 and node.op in ("sum", "mean") and not expand) or (extent == 1 and node.op == "amax"):
        return _columns(group, node, extent, cols, cores, threads, width, span)
    return _rows(group, node, extent, cores, threads, width)
