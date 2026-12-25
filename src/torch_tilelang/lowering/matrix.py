"""Matrix operations preserving Torch input layouts and accumulation precision."""

import math

from tvm import relax, te

from ..errors import UnsupportedGraphError
from ..fx_ops import (
    AddmmSpec, batched_linear_reason, function_name, gemm_shape_reason, linear_args, linear_uses_nt, matmul_args, matmul_uses_multiply,
)
from ..ops.matching import FLOAT_DTYPES


def linear_nt(a, w, b=None):
    """Read a live [N, K] weight and optionally add bias before storing."""
    m, k = map(int, a.shape)
    n = int(w.shape[0])
    axis = te.reduce_axis((0, k), name="k")
    product = te.compute(
        (m, n),
        lambda i, j: te.sum(a[i, axis].astype("float32") * w[j, axis].astype("float32"), axis=axis),
        name="matmul",
    )
    if a.dtype != "float32":
        return te.compute((m, n), lambda i, j: product[i, j].astype(a.dtype), name="cast")
    if b is None:
        return product
    return te.compute((m, n), lambda i, j: product[i, j] + b[j], name="add")


def batched_product(ctx, node):
    lhs, rhs = (ctx.env[arg] for arg in node.args)
    a, b = lhs.struct_info, rhs.struct_info
    if a.ndim != 3 or b.ndim != 3 or a.dtype != b.dtype or a.dtype not in FLOAT_DTYPES:
        raise UnsupportedGraphError("bmm_nt requires matching rank-3 floating point inputs")
    batch, m, k = map(int, a.shape.values)
    batch_b, n, k_b = map(int, b.shape.values)
    reason = gemm_shape_reason((batch, m, k), (batch_b, k_b, n), batched=True)
    if reason or k == 1:
        raise UnsupportedGraphError(reason or "single-product bmm requires signed-zero preservation")

    def bmm_nt(x, y):
        axis = te.reduce_axis((0, k), name="k")
        product = te.compute(
            (batch, m, n),
            lambda z, i, j: te.sum(x[z, i, axis].astype("float32") * y[z, j, axis].astype("float32"), axis=axis),
            name="matmul",
        )
        if x.dtype == "float32":
            return product
        return te.compute((batch, m, n), lambda z, i, j: product[z, i, j].astype(x.dtype), name="cast")

    return ctx.block_builder.emit_te(bmm_nt, lhs, rhs, primfunc_name_hint="bmm_nt")


def linear(ctx, node):
    # Keep live weights in Torch's [N, K] layout. The Ascend GEMM schedule
    # recognizes W[j, k] and can add a row bias in the same kernel.
    x, weight, bias = (ctx.env[arg] if arg is not None else None for arg in linear_args(node))
    leading = ()
    if x.struct_info.ndim >= 3 and bias is None:
        reason = batched_linear_reason(x.struct_info, weight.struct_info)
        if reason:
            raise UnsupportedGraphError(reason)
        leading = tuple(map(int, x.struct_info.shape.values[:-1]))
        x = ctx.reshape(x, (math.prod(leading), int(x.struct_info.shape[-1])))
    elif not linear_uses_nt(x.struct_info, weight.struct_info, bias.struct_info if bias is not None else None):
        # Round once after adding the bias, before any downstream cast.
        if bias is not None:
            bias = ctx.cast(bias, "float32")
        result = ctx.block_builder.emit(relax.op.linear(x, weight, bias, "float32"))
        return ctx.cast(result, x.struct_info.dtype)

    n = int(weight.struct_info.shape[0])
    operands = (x, weight) if bias is None else (x, weight, bias)
    result = ctx.block_builder.emit_te(linear_nt, *operands, primfunc_name_hint="linear_nt")
    return ctx.reshape(result, (*leading, n), fresh_output=True) if leading else result


def addmm(ctx, node):
    spec = AddmmSpec.bind(node)
    bias, lhs, rhs = (ctx.env[arg] for arg in (spec.bias, spec.mat1, spec.mat2))
    if not all(isinstance(getattr(v, "struct_info", None), relax.TensorStructInfo) for v in (bias, lhs, rhs)):
        raise UnsupportedGraphError("addmm requires tensor operands")
    spec.validate_tensors(bias.struct_info, lhs.struct_info, rhs.struct_info)
    product = ctx.block_builder.emit(relax.op.matmul(lhs, rhs, out_dtype="float32"))
    # beta=0 ignores bias values entirely, including NaN and infinity.
    return ctx.block_builder.emit(relax.op.add(bias, product)) if spec.use_bias else product


def matmul(ctx, node):
    lhs_arg, rhs_arg = matmul_args(node)
    lhs, rhs = ctx.env[lhs_arg], ctx.env[rhs_arg]
    if lhs.struct_info.dtype != rhs.struct_info.dtype:
        raise UnsupportedGraphError("GEMM operands must have the same dtype")
    output_dtype = lhs.struct_info.dtype
    name = node.target if node.op == "call_method" else function_name(node.target)
    batched = name == "bmm"
    lhs_shape = tuple(map(int, lhs.struct_info.shape.values))
    rhs_shape = tuple(map(int, rhs.struct_info.shape.values))
    matrices = len(lhs_shape) == len(rhs_shape) == 2
    if name != "matmul" or matrices or ctx.matrix_matmul_only:
        reason = gemm_shape_reason(lhs_shape, rhs_shape, batched=batched)
        if reason is not None:
            raise UnsupportedGraphError(reason)
    if batched and output_dtype not in FLOAT_DTYPES:
        raise UnsupportedGraphError("bmm requires matching fp16/bf16/fp32 matrices")
    if matmul_uses_multiply(name, lhs_shape, rhs_shape, output_dtype):
        # Ascend bmm and 2-D FP16 mm preserve the sign of a one-term
        # product. Initializing a Cube accumulator to zero can lose -0.
        return ctx.block_builder.emit(relax.op.multiply(lhs, rhs))
    value = ctx.block_builder.emit(relax.op.matmul(lhs, rhs, out_dtype="float32"))
    return ctx.cast(value, output_dtype)


CONVERTERS = {
    "linear": linear,
    "addmm": addmm,
    "matmul": matmul,
    "mm": matmul,
    "bmm": matmul,
    "bmm_nt": batched_product,
}
