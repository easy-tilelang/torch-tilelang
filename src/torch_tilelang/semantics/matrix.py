"""Matrix operand normalization. Kernels always receive the physical right operand."""

from __future__ import annotations

import operator
from math import prod

import torch
from torch.nn import functional as F

from ..ir import Spec, Value
from .elementwise import TransposedRows
from .rules import MAX_ELEMENTS, broadcast, check, rule, tensor, view

aten = torch.ops.aten


def matrix(a, b, *, batch=False, transposed=False, bias=None):
    left, right = tensor(a).spec, tensor(b).spec
    rank = 3 if batch else 2
    check(len(left.shape) == len(right.shape) == rank, f"expected two rank-{rank} matrices")
    check(left.dtype == right.dtype and left.shape[:-2] == right.shape[:-2], "matrix operands must match in dtype and batch dimensions")
    k, n = right.shape[-2:][::-1] if transposed else right.shape[-2:]
    check(left.shape[-1] == k, "matrix contraction dimensions differ")
    width = 4 if left.dtype == "float32" else 2
    check(k == 1 or max(left.shape[-1], right.shape[-1]) * width <= MAX_ELEMENTS, "physical row stride exceeds 2^31-1 bytes")
    out = Spec(left.shape[:-1] + (n,), left.dtype)
    check(max(left.size, right.size, out.size) <= MAX_ELEMENTS, "matrix operand or output exceeds the 32-bit element limit")
    args = (a, b)
    if bias is not None:
        spec = tensor(bias).spec
        check(
            spec.dtype == out.dtype and broadcast(out.shape, spec.shape) == out.shape,
            "bias must broadcast to and match the matrix output dtype",
        )
        args += (bias,)
    return Value("bmm" if batch else "mm", out, args, (transposed,))


@rule("mm", torch.mm, "mm", aten.mm.default)
@rule("bmm", torch.bmm, "bmm", aten.bmm.default)
def multiply(op, a, b, /, *, out=None, out_dtype=None):
    check(out is out_dtype is None, "matrix products require a fresh result of the default output dtype")
    if op == "bmm" and isinstance(b, TransposedRows):
        if b.source.spec.shape[-1] == 1:
            batches, n, _ = b.source.spec.shape
            return matrix(a, view(b.source, (batches, 1, n)), batch=True)
        return matrix(a, b.source, batch=True, transposed=True)
    return matrix(a, b, batch=op == "bmm")


@rule("matmul", operator.matmul, torch.matmul, "matmul", aten.matmul.default)
def matmul(op, a, b, /, *, out=None):
    check(out is None, "matrix products require a fresh result")
    left, right = tensor(a).spec.shape, tensor(b).spec.shape
    check(left and right, "matmul requires at least one dimension per input")
    if len(left) == len(right) == 2:
        return matrix(a, b)
    # The offline importer also admits products reducible to mm/bmm by metadata alone.
    if len(right) <= 2:
        a = view(a, (prod(left[:-1]), left[-1]))
        b = view(b, (right[0], 1)) if len(right) == 1 else b
        return view(matrix(a, b), left[:-1] + right[1:])
    batches = broadcast(left[:-2], right[:-2])

    def expand(x):
        shape = x.spec.shape
        matrix_shape = shape[-2:] if len(shape) > 1 else (1, shape[-1])
        if shape[:-2] != batches:
            x = Value("broadcast", Spec(batches + matrix_shape, x.spec.dtype), (x,))
        if len(batches) > 1:
            x = view(x, (prod(batches),) + matrix_shape)
        return x

    product = matrix(expand(a), expand(b), batch=True)
    shape = batches + left[-2:-1] + right[-1:]
    return product if product.spec.shape == shape else view(product, shape, fresh=True)


@rule("addmm", torch.addmm, "addmm", aten.addmm.default)
def addmm(op, input, mat1, mat2, *, beta=1, alpha=1, out=None, out_dtype=None):
    check(out is out_dtype is None, "addmm requires a fresh result of the default output dtype")
    check(
        type(alpha) in (int, float) and alpha == 1 and type(beta) in (int, float) and beta in (0, 1),
        "addmm requires alpha=1 and beta=0 or 1",
    )
    tensor(input, {"float32"})
    result = matrix(mat1, mat2, bias=input)
    # Validate beta=0 bias broadcasting without introducing a read of its data.
    if beta == 0:
        return Value(result.op, result.spec, (mat1, mat2), result.attrs)
    return result


@rule("linear", F.linear, aten.linear.default)
def linear(op, input, weight, bias=None):
    shape = tensor(input).spec.shape
    check(len(shape) >= 2, "linear requires an input of at least rank 2")
    if len(shape) == 2:
        return matrix(input, weight, transposed=True, bias=bias)
    check(bias is None and shape[-1] > 1, "higher-rank linear requires no bias and K > 1 for signed-zero semantics")
    flattened = view(input, (prod(shape[:-1]), shape[-1]))
    product = matrix(flattened, weight, transposed=True)
    return view(product, shape[:-1] + product.spec.shape[-1:], fresh=True)
