"""Direct global-memory kernels for independent segments and paired indices."""

from math import ceil, gcd, prod

import tilelang.ascend.language as T

from ..ir import Group
from .vector import buffers, step_index


def _partition(counts, cores, threads):
    """Divide the concatenated iteration space in proportion to segment work.

    Boundary cores may process several small segments. Every segment still
    gets a contiguous range and a compile-time constant iteration count.
    """
    warps = [ceil(n / 32) for n in counts]
    total = sum(warps)
    blocks = min(cores, total)
    start = 0
    result = []
    for count, work in zip(counts, warps, strict=True):
        lo = start * blocks // total
        start += work
        hi = min(lo + work, (start * blocks + total - 1) // total)
        lanes = min(threads, 32 * ceil(count / (32 * (hi - lo))))
        result.append((lo, hi, lanes, ceil(count / (lanes * (hi - lo)))))
    return blocks, result


def _index(value, size):
    return T.cast(value, "int64" if size >= 2**31 else "int32")


@T.macro
def _sum_bag(value, srcs, dst, pos, step):
    ids, table, offsets = value.args
    num_bags, width = value.spec.shape
    bag, col = pos // width, pos % width
    start = T.cast(srcs[offsets][bag], "int32")
    # The last bag extends to the end of the IDs, even with a sentinel.
    # Bind a valid load before Select. PTO evaluates both operands.
    following = srcs[offsets][T.min(bag + 1, num_bags - 1)]
    stop = T.Select(bag + 1 < num_bags, T.cast(following, "int32"), ids.spec.size)
    sums = T.alloc_local((step,), "float32")
    for v in T.vectorized(step):
        sums[v] = 0.0
    # Load two independent indices before accessing the table. Keep the FP32
    # additions in input order because regrouping terms changes rounding.
    for pair in T.serial((stop - start) // 2):
        p = start + 2 * pair
        a = _index(srcs[ids][p], table.spec.size)
        b = _index(srcs[ids][p + 1], table.spec.size)
        for v in T.vectorized(step):
            sums[v] += T.cast(srcs[table][a * width + col + v], "float32")
        for v in T.vectorized(step):
            sums[v] += T.cast(srcs[table][b * width + col + v], "float32")
    if (stop - start) % 2 != 0:
        # The bound inferred for stop - 1 uses an exclusive limit of size + 1.
        last = _index(srcs[ids][_index(stop, ids.spec.size + 1) - 1], table.spec.size)
        for v in T.vectorized(step):
            sums[v] += T.cast(srcs[table][last * width + col + v], "float32")
    for v in T.vectorized(step):
        dst[pos + v] = T.cast(sums[v], value.spec.dtype)


def _segments(group, cores, threads, width):
    cat = group.nodes[0] if group.nodes[0].op == "cat" else None
    jobs = []
    widths = []
    offset = 0
    if cat is not None:
        axis = cat.attrs[0]
        out_span = prod(cat.spec.shape[axis:])
        rows = prod(cat.spec.shape[:axis])
        for src in cat.args:
            span = prod(src.spec.shape[axis:])
            step = gcd(width, src.spec.alignment, src.spec.shape[-1], offset, out_span if rows > 1 else 0)
            widths.append(step)
            jobs.append((src, span, offset, step, src.spec.size // step))
            offset += span
    else:
        for dst in group.outputs:
            _, table, _ = dst.args
            columns = dst.spec.shape[1]
            step = gcd(width, table.spec.alignment, columns)
            widths.append(step)
            jobs.append((dst, columns, 0, step, dst.spec.size // step))

    blocks, ranges = _partition([j[-1] for j in jobs], cores, threads)
    jobs = tuple(zip(jobs, ranges))

    @T.prim_func
    def segments():
        srcs, dsts = buffers(group)
        with T.Kernel(blocks) as block:
            for job, assignment in jobs:
                value, span, begin, step, count = job
                lo, hi, lanes, rounds = assignment
                if block >= lo and block < hi:
                    with T.SimtVF(threads=lanes):
                        lane = T.get_thread_binding()
                        for turn in T.serial(rounds):
                            tick = step_index(turn, rounds * (hi - lo) * lanes * step)
                            item = (tick * (hi - lo) + block - lo) * lanes + lane
                            if item < count:
                                pos = item * step
                                if cat is not None:
                                    if rows == 1 or span == out_span:
                                        dest = _index(pos, cat.spec.size) + begin
                                    else:
                                        dest = _index(pos // span, cat.spec.size) * out_span + begin + pos % span
                                    for v in T.vectorized(step):
                                        dsts[group.root][dest + v] = T.cast(srcs[value][pos + v], group.root.spec.dtype)
                                else:
                                    _sum_bag(value, srcs, dsts[value], pos, step)

    if cat is not None:
        name = "concat" if group.root is cat else "concat_cast"
    else:
        name = "embedding_bag" if len(jobs) == 1 else "grouped_embedding_bag"
    result = segments.with_attr("tl.graph_schedule", name).with_attr("tl.graph_vector_width", min(widths))
    if len(set(widths)) > 1:
        result = result.with_attr("tl.graph_vector_widths", widths)
    return result


def _paired(group, cores, threads):
    dst = group.root
    dot = dst.op == "indexed_dot"
    x, *rest, row_ids, col_ids = dst.args
    length = row_ids.spec.size
    rows = x.spec.shape[1]
    if dot:
        (y,) = rest
        cols = y.spec.shape[1]
        k = x.spec.shape[2]
    else:
        cols = x.spec.shape[2]
    # Give a warp to each dot so that neighboring lanes read contiguous
    # reduction elements. Gathering a single value needs only one lane.
    lanes = 32 if dot else 1
    count = dst.spec.size
    blocks = min(cores, ceil(count * lanes / 32))
    threads = min(threads, 32 * ceil(count * lanes / (blocks * 32)))
    stride = threads // lanes * blocks
    rounds = ceil(count / stride)

    @T.prim_func
    def paired():
        srcs, dsts = buffers(group)
        with T.Kernel(blocks) as block, T.SimtVF(threads=threads):
            thread = T.get_thread_binding()
            for turn in T.serial(rounds):
                pos = step_index(turn, rounds * stride) * stride + block * (threads // lanes) + thread // lanes
                if pos < count:
                    batch, coord = pos // length, pos % length
                    i = _index(srcs[row_ids][coord], x.spec.size)
                    j = _index(srcs[col_ids][coord], x.spec.size if not dot else y.spec.size)
                    r = T.Select(i < 0, i + rows, i)
                    c = T.Select(j < 0, j + cols, j)
                    if dot:
                        lane = thread % lanes
                        acc = T.alloc_var("float32", init=0.0)
                        for p in T.serial(ceil(k / lanes)):
                            t = p * lanes + lane
                            if t < k:
                                a = srcs[x][(batch * rows + r) * k + t]
                                b = srcs[y][(batch * cols + c) * k + t]
                                acc += T.cast(a, "float32") * T.cast(b, "float32")
                        total = T.warp_reduce_sum(acc)
                        if lane == 0:
                            dsts[dst][pos] = T.cast(total, dst.spec.dtype)
                    else:
                        offset = (_index(batch, x.spec.size) * rows + r) * cols + c
                        dsts[dst][pos] = srcs[x][offset]

    return paired.with_attr("tl.graph_schedule", dst.op)


def emit(group: Group, cores: int, threads=256, width=4):
    if group.root.op in ("indexed_dot", "gather"):
        return _paired(group, cores, threads)
    return _segments(group, cores, threads, width)
