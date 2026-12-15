"""Shared contract and canonical TE computation for standalone graph Softmax."""

import math

from tilelang import tvm

SOFTMAX_ATTR = "torch_tilelang.softmax_last_axis"


def supports_softmax_last_axis(shape, input_dtype, output_dtype, dim):
    return (
        len(shape) == 3
        and all(isinstance(n, int) and n > 0 for n in shape)
        and dim in (2, -1)
        and str(input_dtype) == str(output_dtype)
        and (
            (str(input_dtype) == "bfloat16" and shape[-1] == 128)
            or (str(input_dtype) == "float32" and shape[-1] in (128, 256, 512, 1024))
        )
        and math.prod(shape) <= 2**31 - 1
    )


def softmax_last_axis(x):
    te = tvm.te
    rows, width = x.shape[:-1], x.shape[-1]
    k_max = te.reduce_axis((0, width), name="k_max")
    maximum = te.compute(rows, lambda b, m: te.max(x[b, m, k_max].astype("float32"), axis=k_max), name="row_max")
    shifted_exp = te.compute(
        x.shape, lambda b, m, j: te.exp(x[b, m, j].astype("float32") - maximum[b, m]), name="shifted_exp"
    )
    k_sum = te.reduce_axis((0, width), name="k_sum")
    total = te.compute(rows, lambda b, m: te.sum(shifted_exp[b, m, k_sum], axis=k_sum), name="row_sum")
    return te.compute(x.shape, lambda b, m, j: (shifted_exp[b, m, j] / total[b, m]).astype(x.dtype), name="softmax")
