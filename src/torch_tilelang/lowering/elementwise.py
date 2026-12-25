"""Elementwise conversions and legalizers preserving Torch scalar arithmetic."""

from functools import partial

import torch
from tvm import relax, te, tirx, topi

from ..capabilities.views import supported_cast_args
from ..errors import UnsupportedGraphError
from ..fx_ops import CAST_METHODS, gelu_input, gelu_input_reason
from ..gelu import gelu_exact_bf16
from ..ops.matching import FLOAT_DTYPES


def _unary(x, name, op):
    def compute(*indices):
        return op(x[indices].astype("float32")).astype(x.dtype)

    return te.compute(x.shape, compute, name=name)


def relu(x):
    # The ordered comparison maps both signs of zero to +0 and preserves NaN.
    return _unary(x, "relu", lambda v: tirx.Select(v <= 0, tirx.const(0, "float32"), v))


def _silu(x):
    # A separate reciprocal can flush sigmoid(-88) while the product is still normal.
    return _unary(x, "silu", lambda v: v / (1.0 + tirx.exp(-v)))


def _sigmoid(x):
    return _unary(x, "sigmoid", lambda v: 1.0 / (1.0 + tirx.exp(-v)))


def _legalize_unary(te_op, bb, call):
    return bb.call_te(te_op, call.args[0], primfunc_name_hint=call.op.name.rsplit(".", 1)[-1])


def _legalize_binary(bb, call):
    lhs, rhs = call.args
    if lhs.same_as(rhs):
        # Give the second formal buffer a distinct ABI name, keeping the same
        # input tensor and scalar operation (including NaN-sensitive x - x).
        rhs = bb.emit(rhs, name_hint="binary_rhs")
        return bb.call_te(getattr(topi, call.op.name.removeprefix("relax.")), lhs, rhs)
    # The default legalizer embeds scalar constants into TIR. Its arithmetic
    # folding treats x * 0 as 0 and x + 0 as x, losing NaNs and signed zeros.
    # Keep zero constants as tensor inputs so later passes cannot fold them.
    if any(
        isinstance(arg, relax.Constant) and arg.struct_info.ndim == 0 and torch.from_dlpack(arg.data).item() == 0
        for arg in call.args
    ):
        return bb.call_te(getattr(topi, call.op.name.removeprefix("relax.")), *call.args)
    return call.op.get_attr("FLegalize")(bb, call)


LEGALIZERS = {
    **dict.fromkeys(("relax.add", "relax.subtract", "relax.multiply", "relax.divide"), _legalize_binary),
    "relax.nn.relu": partial(_legalize_unary, relu),
    "relax.nn.silu": partial(_legalize_unary, _silu),
    "relax.sigmoid": partial(_legalize_unary, _sigmoid),
}


def _tensor_input(ctx, node):
    arg = node.args[0] if node.args else node.kwargs.get("input", node.kwargs.get("self"))
    return ctx.env[arg]


def silu(ctx, node):
    return ctx.block_builder.emit(relax.op.nn.silu(_tensor_input(ctx, node)))


def dropout(ctx, node):
    # TVM treats every dropout as identity. Only evaluation has that
    # storage and randomness contract for all supported probabilities.
    if node.op == "call_module":
        module = ctx.named_modules[node.target]
        training, p = module.training, module.p
    else:
        key = "train" if node.target is torch.dropout else "training"
        training = node.args[2] if len(node.args) > 2 else node.kwargs.get(key, True)
        p = node.args[1] if len(node.args) > 1 else node.kwargs.get("p", 0.5)
    if training is not False or type(p) not in (int, float) or not 0 <= p <= 1:
        raise UnsupportedGraphError("Graph conversion requires evaluation dropout with a static probability in [0, 1]")
    return _tensor_input(ctx, node)


def gelu(ctx, node):
    module = ctx.named_modules[node.target] if node.op == "call_module" else None
    value = ctx.env[gelu_input(node, module)]
    shape = tuple(map(int, value.struct_info.shape.values))
    reason = gelu_input_reason(value.struct_info.dtype, shape)
    if reason is not None:
        raise UnsupportedGraphError(reason)
    return ctx.block_builder.emit_te(gelu_exact_bf16, value, primfunc_name_hint="gelu")


def cast_tensor(ctx, node):
    args = supported_cast_args(node)
    value, target = ctx.env[args.input], ctx.resolve(args.target)
    if target is None:
        return value
    dtype = target.struct_info.dtype if isinstance(target, relax.Expr) else ctx.dtype(target)
    if dtype not in FLOAT_DTYPES:
        raise UnsupportedGraphError("Graph casts support float16, bfloat16, and float32")
    return ctx.cast(value, dtype)


def square_power(ctx, node):
    args = ctx.retrieve_args(node)
    if len(args) != 2 or not isinstance(args[1], int | float) or args[1] != 2:
        raise UnsupportedGraphError("Ascend graph pow currently supports only the constant exponent 2")
    return ctx.block_builder.emit(relax.op.multiply(args[0], args[0]))


def _tensor_arithmetic(ctx, lhs, rhs, op):
    left, right = lhs.struct_info, rhs.struct_info
    compute_dtype = ctx.promote(left.dtype, right.dtype)
    if compute_dtype is None:
        return ctx.block_builder.emit(op(lhs, rhs))
    result = ctx.block_builder.emit(op(ctx.cast(lhs, compute_dtype), ctx.cast(rhs, compute_dtype)))
    if (left.ndim == 0) != (right.ndim == 0):
        # Ascend computes the mixed floating-point operation in FP32.
        # Torch's result type also depends on whether an operand is
        # zero-dimensional. Narrow the result after the operation.
        operands = [
            torch.empty(() if info.ndim == 0 else (1,), dtype=getattr(torch, str(info.dtype)), device="meta")
            for info in (left, right)
        ]
        result_dtype = ctx.dtype(torch.result_type(*operands))
        if result_dtype != compute_dtype:
            # CPU eager can round the scalar before the operation.
            # A CPU sample may still be used for an offline NPU build.
            ctx.requires_ascend_scalar_rounding = True
            result = ctx.cast(result, result_dtype)
    return result


def binary(ctx, node, *, op):
    args = ctx.retrieve_args(node)
    if op in (relax.op.add, relax.op.subtract):
        # A separate scale can round or overflow before the sum.
        alpha = args[2] if len(args) > 2 else node.kwargs.get("alpha", 1)
        if not isinstance(alpha, int | float) or alpha != 1:
            raise UnsupportedGraphError("Graph add/sub currently requires alpha=1")
    if op is relax.op.divide:
        rounding_mode = args[2] if len(args) > 2 else node.kwargs.get("rounding_mode")
        if rounding_mode is not None:
            return ctx.defaults["div"](node)
    lhs, rhs = args[:2]
    if isinstance(lhs, relax.Expr) and isinstance(rhs, relax.Expr):
        return _tensor_arithmetic(ctx, lhs, rhs, op)
    tensor = lhs if isinstance(lhs, relax.Expr) else rhs
    scalar = rhs if isinstance(lhs, relax.Expr) else lhs
    if not isinstance(tensor, relax.Expr) or not isinstance(scalar, int | float):
        raise UnsupportedGraphError("Graph arithmetic requires tensors and real numeric scalars")
    dtype = tensor.struct_info.dtype
    # Ascend Torch scalar arithmetic uses fp32 opmath for fp16/bf16.
    # Narrowing the scalar first can change later results even when the
    # first correctness sample happens to agree (for example zero inputs).
    compute_dtype = "float32" if dtype in ("float16", "bfloat16") else dtype
    lhs = ctx.cast(lhs, compute_dtype) if isinstance(lhs, relax.Expr) else relax.const(lhs, compute_dtype)
    rhs = ctx.cast(rhs, compute_dtype) if isinstance(rhs, relax.Expr) else relax.const(rhs, compute_dtype)
    return ctx.cast(ctx.block_builder.emit(op(lhs, rhs)), dtype)


DIVISIONS = ("div", "divide", "truediv", "true_divide")
CONVERTERS = {
    "add": partial(binary, op=relax.op.add),
    **dict.fromkeys(("sub", "subtract"), partial(binary, op=relax.op.subtract)),
    **dict.fromkeys(("mul", "multiply"), partial(binary, op=relax.op.multiply)),
    **dict.fromkeys(DIVISIONS, partial(binary, op=relax.op.divide)),
    **dict.fromkeys(CAST_METHODS, cast_tensor),
    **dict.fromkeys(("pow", "__pow__"), square_power),
    **dict.fromkeys(("silu", torch.nn.SiLU), silu),
    **dict.fromkeys(("gelu", torch.nn.GELU), gelu),
    **dict.fromkeys(("dropout", torch.nn.Dropout), dropout),
}
