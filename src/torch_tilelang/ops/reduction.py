"""Keep Torch's input types on single-axis sums across casts and TIR fusion."""

from tvm import te, topi


SUM_TYPES = "tl.sum_types"


def emit_sum(builder, value, axis, keepdim, *, mean, input_dtype, output_dtype):
    """Accumulate in FP32, retaining the original reduction signature on the block."""

    def compute(x):
        extent = x.shape[axis]
        shape = (*x.shape[:axis], *((1,) if keepdim else ()), *x.shape[axis + 1:])
        k = te.reduce_axis((0, extent), name="k")

        def reduce(*indices):
            return te.sum(x[(*indices[:axis], k, *indices[axis + int(keepdim):])], axis=k)

        total = te.compute(shape, reduce, name="sum", attrs={SUM_TYPES: [input_dtype, output_dtype]})
        return topi.divide(total, extent) if mean else total

    return builder.emit_te(compute, value, primfunc_name_hint="mean" if mean else "sum")
