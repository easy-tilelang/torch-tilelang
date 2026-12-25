"""Reduction, normalization and Softmax lowerings with FP32 accumulation."""

from functools import partial

import torch
from tvm import relax, tirx

from ..errors import UnsupportedGraphError
from ..fx_ops import reduction_args, rms_norm_args, rms_norm_argument_reason, softmax_args
from ..ops.matching import FLOAT_DTYPES
from ..softmax import SOFTMAX_ATTR, softmax_last_axis, supports_softmax_last_axis


def reduction(ctx, node, op, *, cast_input=False):
    args = reduction_args(node)
    value = ctx.env[args.input]
    output_dtype = ctx.dtype(args.dtype or value.struct_info.dtype)
    if output_dtype not in FLOAT_DTYPES:
        raise UnsupportedGraphError("Ascend graph reductions support floating point dtypes only")
    if cast_input:
        value = ctx.cast(value, output_dtype)
    value = ctx.cast(value, "float32")
    value = ctx.block_builder.emit(op(value, axis=args.dim, keepdims=args.keepdim))
    return ctx.cast(value, output_dtype)


def rms_norm(ctx, node):
    if node.op == "call_module":
        module = ctx.named_modules[node.target]
        arg = node.args[0] if node.args else node.kwargs["x"]
        shape, weight, eps = module.normalized_shape, None, module.eps
    else:
        arg, shape, weight, eps = rms_norm_args(node)
    value = ctx.env[arg]
    input_shape = tuple(int(dim) for dim in value.struct_info.shape.values)
    reason = rms_norm_argument_reason(shape, eps, input_shape)
    if reason is not None:
        raise UnsupportedGraphError(reason)
    output_dtype = value.struct_info.dtype
    x = ctx.cast(value, "float32")
    emit = ctx.block_builder.emit
    squares = emit(relax.op.square(x))
    mean_square = emit(relax.op.mean(squares, axis=-1, keepdims=True))
    # Torch's default epsilon uses the accumulation dtype for all three
    # input dtypes. The affine multiply precedes the final narrowing cast.
    epsilon = torch.finfo(torch.float32).eps if eps is None else eps
    stabilized = emit(relax.op.add(mean_square, relax.const(epsilon, "float32")))
    scale = emit(relax.op.rsqrt(stabilized))
    normalized = emit(relax.op.multiply(x, scale))
    if weight is not None:
        w = ctx.env[weight]
        if tuple(int(dim) for dim in w.struct_info.shape.values) != tuple(shape):
            raise UnsupportedGraphError("RMSNorm weight shape must match normalized_shape")
        if w.struct_info.dtype not in FLOAT_DTYPES:
            raise UnsupportedGraphError("RMSNorm weight must have a supported floating point dtype")
        normalized = emit(relax.op.multiply(normalized, ctx.cast(w, "float32")))
    return ctx.cast(normalized, output_dtype)


def softmax(ctx, node):
    module = ctx.named_modules[node.target] if node.op == "call_module" else None
    args = softmax_args(node, module)
    value = ctx.env[args.input]
    dim = ctx.resolve(args.effective_dim(value.struct_info.ndim))
    if dim is None:
        raise UnsupportedGraphError("Softmax requires an explicit dimension")
    dtype = ctx.resolve(args.dtype)
    output_dtype = ctx.dtype(dtype or value.struct_info.dtype)
    if output_dtype not in FLOAT_DTYPES:
        raise UnsupportedGraphError("Ascend graph softmax supports floating point dtypes only")
    info = value.struct_info
    if isinstance(info.shape, relax.ShapeExpr) and all(isinstance(n, tirx.IntImm) for n in info.shape.values):
        shape = tuple(int(n) for n in info.shape.values)
        if supports_softmax_last_axis(shape, info.dtype, output_dtype, dim):
            return ctx.block_builder.emit_te(
                softmax_last_axis, value, primfunc_name_hint="softmax_last_axis", primfunc_attrs={SOFTMAX_ATTR: 1}
            )
    # Keep an executable decomposed path for the other supported shapes and dtypes.
    value = ctx.cast(value, output_dtype)
    value = ctx.cast(value, "float32")
    maximum = ctx.block_builder.emit(relax.op.max(value, axis=dim, keepdims=True))
    shifted = ctx.block_builder.emit(relax.op.subtract(value, maximum))
    exponentials = ctx.block_builder.emit(relax.op.exp(shifted))
    total = ctx.block_builder.emit(relax.op.sum(exponentials, axis=dim, keepdims=True))
    value = ctx.block_builder.emit(relax.op.divide(exponentials, total))
    return ctx.cast(value, output_dtype)


CONVERTERS = {
    "sum": partial(reduction, op=relax.op.sum, cast_input=True),
    "mean": partial(reduction, op=relax.op.mean, cast_input=True),
    "amax": partial(reduction, op=relax.op.max),
    **dict.fromkeys(("softmax", torch.nn.Softmax), softmax),
    **dict.fromkeys(("rms_norm", torch.nn.RMSNorm), rms_norm),
}
