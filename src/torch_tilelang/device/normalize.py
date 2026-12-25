"""Keep a small matrix in thread-local storage across normalization steps."""

from math import ceil

import tilelang.ascend.language as T

from .reduce import short_sum
from .vector import buffers, step_index


def _runs(steps):
    """Compress repeated pairs without changing their chronological order."""
    i = 0
    while i < len(steps):
        pair = steps[i : i + 2]
        i += len(pair)
        repeats = 1
        while steps[i : i + 2] == pair:
            repeats += 1
            i += 2
        yield repeats, pair


def emit(group, cores, threads, width):
    node = group.root
    rows, cols = node.spec.shape[-2:]
    size = rows * cols
    count = node.spec.size // size
    blocks = min(cores, ceil(count / 32))
    threads = min(threads, 32 * ceil(count / (blocks * 32)))
    stride = blocks * threads
    rounds = ceil(count / stride)
    runs = tuple(_runs(node.attrs))

    @T.prim_func
    def normalize():
        data, outputs = buffers(group)
        with T.Kernel(blocks) as block, T.SimtVF(threads=threads):
            tile = T.alloc_local((rows, cols), "float32")
            total = T.alloc_local((1,), "float32")
            lane = T.get_thread_binding()
            for outer in T.serial(rounds):
                batch = step_index(outer, rounds * stride * size) * stride + block * threads + lane
                if batch < count:
                    for r, c in T.grid(rows, cols):
                        tile[r, c] = data[node.args[0]][batch * size + r * cols + c]
                    for repeats, pair in runs:
                        for step in T.serial(repeats):
                            for axis, eps in pair:
                                if axis == len(node.spec.shape) - 1:
                                    for r in T.unroll(rows):
                                        total[0] = short_sum(tuple(tile[r, c] for c in range(cols)), True)
                                        for c in T.unroll(cols):
                                            tile[r, c] /= total[0] + eps
                                else:
                                    for c in T.unroll(cols):
                                        total[0] = short_sum(tuple(tile[r, c] for r in range(rows)), cols == 1)
                                        for r in T.unroll(rows):
                                            tile[r, c] /= total[0] + eps
                    for r, c in T.grid(rows, cols):
                        outputs[node][batch * size + r * cols + c] = tile[r, c]

    return normalize.with_attr("tl.graph_schedule", "normalization")
