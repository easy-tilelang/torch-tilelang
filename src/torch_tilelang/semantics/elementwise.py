"""Floating point arithmetic, dtype queries and storage-preserving views."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from math import prod

import torch
from torch.nn import functional as F

from ..ir import Spec, Value
from .rules import FLOATS, INDICES, MAX_ELEMENTS, UNKNOWN, axis, broadcast, cast, check, floating_dtype, offline_rule, rule, tensor, view

aten = torch.ops.aten


@rule("add", operator.add, torch.add, "add", aten.add.Tensor, aten.add.Scalar)
@rule("sub", operator.sub, torch.sub, torch.subtract, "sub", "subtract", aten.sub.Tensor, aten.sub.Scalar)
def add_sub(op, x, y, /, *, alpha=1):
    check(type(alpha) in (float, int) and alpha == 1, "add/sub require alpha=1")
    return binary(op, x, y)


@rule(
    "div",
    operator.truediv,
    torch.div,
    torch.divide,
    torch.true_divide,
    "div",
    "divide",
    "true_divide",
    aten.div.Tensor,
    aten.div.Scalar,
    aten.div.Tensor_mode,
    aten.div.Scalar_mode,
    aten.true_divide.Tensor,
    aten.true_divide.Scalar,
)
def divide(op, x, y, /, *, rounding_mode=None):
    check(rounding_mode is None, "division with rounding is unsupported")
    return binary(op, x, y)


@rule("mul", operator.mul, torch.mul, torch.multiply, "mul", "multiply", aten.mul.Tensor, aten.mul.Scalar)
def binary(op, x, y, /):
    operands = [tensor(a).spec for a in (x, y) if type(a) not in (float, int)]
    check(operands, "arithmetic requires a tensor operand")
    first = operands[0]
    if len(operands) == 1:
        spec = Spec(first.shape, first.dtype)
    else:
        second = operands[1]
        # A zero-dimensional float does not widen a higher-rank float.
        if bool(first.shape) != bool(second.shape):
            dtype = first.dtype if first.shape else second.dtype
        else:
            dtype = floating_dtype(torch.promote_types(first.torch_dtype, second.torch_dtype))
        spec = Spec(broadcast(first.shape, second.shape), dtype)
    return Value(op, spec, (x, y))


@rule("relu", F.relu)
@rule("silu", F.silu)
def activation(op, x, /, inplace=False):
    check(inplace is False, "in-place activation")
    return unary(op, x)


@rule("gelu", F.gelu, aten.gelu.default)
def gelu(op, x, /, *, approximate="none"):
    check(type(approximate) is str and approximate == "none", "GELU requires approximate='none'")
    check(x is not UNKNOWN, "GELU requires known bfloat16 input metadata at partition time")
    spec = tensor(x, {"bfloat16"}).spec
    check(spec.shape and spec.size <= MAX_ELEMENTS, "GELU requires a non-scalar tensor within the 32-bit element limit")
    return unary(op, x)


@rule("square", operator.pow, torch.pow, "pow", "__pow__", aten.pow.Tensor_Scalar)
def power(op, x, exponent, /):
    check(type(exponent) in (float, int) and exponent == 2, "only a constant exponent of 2 is supported")
    return unary(op, x)


@rule("relu", torch.relu, "relu", aten.relu.default)
@rule("silu", aten.silu.default)
@rule("sigmoid", torch.sigmoid, F.sigmoid, "sigmoid", aten.sigmoid.default)
@rule("exp", torch.exp, "exp", aten.exp.default)
@rule("sqrt", torch.sqrt, "sqrt", aten.sqrt.default)
@rule("rsqrt", torch.rsqrt, "rsqrt", aten.rsqrt.default)
@rule("square", torch.square, "square", aten.square.default)
def unary(op, x, /):
    spec = tensor(x).spec
    out = Spec(spec.shape, spec.dtype)
    return Value("mul", out, (x, x)) if op == "square" else Value(op, out, (x,))


@rule("dtype", getattr)
def dtype_query(op, x, attr, /):
    check(type(attr) is str and attr == "dtype", "only tensor dtype queries may be folded")
    return tensor(x).spec.torch_dtype


@rule("cast", "float")
@rule("cast_half", "half")
@rule("cast_bfloat16", "bfloat16")
def named_cast(op, x, /, *, memory_format=torch.preserve_format):
    check(memory_format is torch.preserve_format, "casts cannot change layout")
    dtype = {"cast": "float32", "cast_half": "float16", "cast_bfloat16": "bfloat16"}[op]
    return cast(tensor(x), dtype)


@rule("type_as", "type_as", aten.type_as.default)
def type_as(op, x, /, other):
    return cast(tensor(x), tensor(other).spec.dtype)


@rule("to", "to", aten.to.dtype, aten.to.other)
def to(op, x, /, dtype=None, non_blocking=False, copy=False, *, tensor=None, memory_format=None):
    check(copy is False and type(non_blocking) is bool, "copy=True is unsupported")
    check(memory_format is None or memory_format is torch.preserve_format, "casts cannot change layout")
    check(tensor is None or dtype is None, "ambiguous cast target")
    target = tensor if tensor is not None else dtype
    if isinstance(target, Value):
        return type_as(op, x, target)
    return convert(x, target)


def convert(x, target):
    return cast(tensor(x), floating_dtype(target))


@rule("view", "view", "reshape", torch.reshape, aten.view.default, aten.reshape.default)
def reshape(op, x, /, *dims, shape=None, size=None):
    check((len(dims) > 0) + (shape is not None) + (size is not None) == 1, "expected one reshape specification")
    if not dims:
        dims = (shape if size is None else size,)
    if len(dims) == 1 and isinstance(dims[0], (list, tuple)):
        dims = tuple(dims[0])
    check(
        all(type(d) is int and (d == -1 or d > 0) for d in dims) and dims.count(-1) <= 1,
        "expected static positive sizes and at most one -1",
    )
    x = tensor(x, FLOATS | INDICES)
    if -1 in dims:
        inferred, rem = divmod(x.spec.size, -prod(dims))
        check(not rem and inferred > 0, "cannot infer a valid view size")
        dims = tuple(inferred if d == -1 else d for d in dims)
    return view(x, dims)


@dataclass(frozen=True)
class TransposedRows:
    """Marker consumed only by a neighboring batched matrix multiplication."""

    source: Value


@rule("transpose", "t", torch.t, aten.t.default)
def t(op, x, /):
    return transpose(op, x, 0, 1)


@rule("transpose", "transpose", torch.transpose, aten.transpose.int)
def transpose(op, x, /, dim0, dim1):
    spec = tensor(x).spec
    rank = len(spec.shape)
    check(
        rank in (2, 3) and {axis(dim0, rank), axis(dim1, rank)} == {rank - 2, rank - 1}, "expected a swap of the last two matrix dimensions"
    )
    if rank == 3:
        return TransposedRows(x)
    check(min(spec.shape) > 1, "transpose requires two nontrivial contiguous dimensions")
    return Value("view", Spec(spec.shape[::-1], spec.dtype, not spec.transpose, spec.alignment), (x,))


@rule("neg", operator.neg, torch.neg, "neg", aten.neg.default)
def neg(op, x, /):
    return binary("mul", x, -1.0)


@rule("dropout", F.dropout)
def dropout(op, input, p=0.5, training=True, inplace=False):
    check(training is False and inplace is False and type(p) in (float, int) and 0 <= p <= 1, "only evaluation dropout is supported")
    return tensor(input)


@rule("dropout", torch.dropout, aten.dropout.default)
def aten_dropout(op, input, p, train):
    return dropout(op, input, p, train)


@offline_rule("abs", torch.abs, "abs", operator.abs)
@offline_rule("reciprocal", torch.reciprocal, "reciprocal")
@offline_rule("sign", torch.sign, "sign")
def unary_math(op, input):
    return unary(op, input)


@offline_rule("maximum", torch.max, "max")
@offline_rule("minimum", torch.min, "min")
def extrema(op, input, other):
    tensor(input)
    tensor(other)
    return binary(op, input, other)


@offline_rule("clamp", torch.clamp, "clamp")
def clip(op, input, min=None, max=None):
    check(min is not None or max is not None, "expected a clamp bound")
    bounds = (-float("inf") if min is None else min, float("inf") if max is None else max)
    check(all(type(x) in (int, float) for x in bounds), "expected constant clamp bounds")
    return Value(op, unary(op, input).spec, (input, *bounds))


@offline_rule("clamp", F.hardtanh)
def hardtanh(op, input, min_val=-1.0, max_val=1.0, inplace=False):
    check(inplace is False and min_val <= max_val, "expected out-of-place hardtanh with ordered bounds")
    return clip(op, input, min_val, max_val)


@offline_rule("relu6", F.relu6)
@offline_rule("hardsigmoid", F.hardsigmoid)
@offline_rule("hardswish", F.hardswish)
@offline_rule("selu", F.selu)
def hard_activation(op, input, inplace=False):
    return activation(op, input, inplace)


@offline_rule("elu", F.elu)
def elu(op, input, alpha=1.0, inplace=False):
    check(type(alpha) in (float, int), "expected scalar alpha")
    return Value(op, activation(op, input, inplace).spec, (input, alpha))


@offline_rule("leaky_relu", F.leaky_relu)
def leaky_relu(op, input, negative_slope=0.01, inplace=False):
    check(type(negative_slope) in (float, int), "expected scalar slope")
    return Value(op, activation(op, input, inplace).spec, (input, negative_slope))


@offline_rule("repeat", "repeat")
def repeat(op, x, /, *sizes):
    if len(sizes) == 1 and isinstance(sizes[0], (tuple, list)):
        sizes = sizes[0]
    spec = tensor(x).spec
    check(len(sizes) >= len(spec.shape) and all(type(d) is int and d > 0 for d in sizes), "expected positive repeat factors")
    padded = (1,) * (len(sizes) - len(spec.shape)) + spec.shape
    shape = tuple(d * factor for d, factor in zip(padded, sizes))
    check(prod(shape) <= MAX_ELEMENTS, "repeat output exceeds the 32-bit element limit")
    return Value(op, Spec(shape, spec.dtype), (x,))
