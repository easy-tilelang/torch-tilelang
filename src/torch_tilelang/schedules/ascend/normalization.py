"""Lane-local alternating row and column normalization for small matrices."""

import math

from tilelang.ascend import language as T

from ...ops.normalization import match_normalization
from .operators import _finish, _pairwise_sum, _settings


def try_schedule_normalization(func, config=None):
    params = match_normalization(func)
    if params is None:
        return None
    return _finish(build_normalization(*params, config), func, "alternating_normalization")


def _sum(values, base, length, stride):
    """Use the short-axis reduction order for the corresponding physical stride."""
    terms = [values[base + i * stride] for i in range(int(length))]
    if int(stride) != 1:
        return _pairwise_sum(terms)
    # A contiguous row combines adjacent pairs, carrying any odd tail forward.
    while len(terms) > 1:
        terms = [terms[i] + terms[i + 1] if i + 1 < len(terms) else terms[i] for i in range(0, len(terms), 2)]
    return terms[0]


def build_normalization(shape: tuple[int, ...], first_axis: int, steps: int, epsilon: float, config=None):
    """Each SIMT lane owns a whole matrix through every normalization step."""
    matrices = math.prod(shape[:-2])
    height, width = shape[-2:]
    cores, threads = _settings(config, matrices)
    threads = min(threads, matrices)
    cores = min(cores, math.ceil(matrices / threads))
    tiles = math.ceil(matrices / (threads * cores))
    cells = height * width

    @T.macro
    def normalize(values, denominator, groups, length, group_stride, stride):
        for group in T.unroll(groups):
            base = group * group_stride
            denominator[0] = _sum(values, base, length, stride) + T.float32(epsilon)
            for j in T.unroll(length):
                values[base + j * stride] = values[base + j * stride] / denominator[0]

    @T.prim_func
    def normalize_matrices(X: T.Tensor(shape, "float32"), Y: T.Tensor(shape, "float32")):
        with T.Kernel(cores) as bx:
            x = T.Tensor((matrices, cells), "float32", X.data)
            y = T.Tensor((matrices, cells), "float32", Y.data)
            with T.SimtVF(threads=threads):
                values = T.alloc_local((cells,), "float32")
                denominator = T.alloc_local((1,), "float32")
                for tile in T.serial(tiles):
                    matrix = (tile * cores + bx) * threads + T.get_thread_binding()
                    if matrix < matrices:
                        for k in T.unroll(cells):
                            values[k] = x[matrix, k]
                        for _ in T.serial(steps // 2):
                            if first_axis == -2:
                                normalize(values, denominator, width, height, 1, width)
                                normalize(values, denominator, height, width, width, 1)
                            else:
                                normalize(values, denominator, height, width, width, 1)
                                normalize(values, denominator, width, height, 1, width)
                        if steps % 2:
                            if first_axis == -2:
                                normalize(values, denominator, width, height, 1, width)
                            else:
                                normalize(values, denominator, height, width, width, 1)
                        for k in T.unroll(cells):
                            y[matrix, k] = values[k]

    return normalize_matrices
