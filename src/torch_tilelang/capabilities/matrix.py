"""Logical matrix constraints and the physical rows used by the Ascend baseline."""

import torch

from ..compat.tilelang import gemm_stride_reason
from ..fx_ops import (
    AddmmSpec, batched_linear_reason, gemm_shape_reason, has_default_matmul_output, linear_args, linear_uses_nt,
    matmul_args, matmul_uses_multiply,
)
from .core import Call


def _stride_reason(lhs, rhs, dtype, *, nt=False):
    """Derive physical row widths from the logical [..., M, K] and [..., K, N] shapes."""
    if lhs is None and rhs is None:
        return None
    k = lhs[-1] if lhs else rhs[-2]
    # K is always required. Check N only if a non-transposed RHS is certain.
    width = rhs[-1] if rhs and nt is False else k
    return gemm_stride_reason((k,), (width,), getattr(torch, dtype).itemsize)


def linear(call: Call):
    arg, weight, bias = linear_args(call.node)
    x, w, b = (call.inputs.get(key) for key in (arg, weight, bias))
    if x is not None:
        if x.ndim < 2:
            return "linear requires a matrix or a batched input"
        if x.ndim > 2 and bias is not None:
            return f"linear with bias requires a rank-2 input, got rank {x.ndim}"
    if w is not None and w.ndim != 2:
        return "linear requires a weight matrix"
    if reason := call.check_floating():
        return reason
    if len({t.dtype for t in (x, w, b) if t is not None}) > 1:
        return "linear requires matching operand dtypes"
    if x is not None and x.ndim > 2:
        if reason := batched_linear_reason(x, w):
            return reason
        # Both flattened input and live weight have physical width K.
        return _stride_reason(x.shape, None, x.dtype)
    lhs, rhs = x.shape if x else None, w.shape[::-1] if w else None
    if reason := gemm_shape_reason(lhs, rhs, batched=False):
        return reason
    if w is None:
        return _stride_reason(lhs, None, x.dtype) if x else None
    nt = linear_uses_nt(x, w, b, bias_unknown=bias is not None and b is None)
    return _stride_reason(lhs, rhs, w.dtype, nt=nt)


def matmul(call: Call):
    if not has_default_matmul_output(call.node):
        return "GEMM requires the default output dtype and a fresh output"
    a, b = (call.inputs.get(arg) for arg in matmul_args(call.node))
    batched = call.name in ("bmm", "bmm_nt")
    if reason := call.check_floating():
        return reason
    if a is None and b is None:
        return None
    if a is not None and b is not None and a.dtype != b.dtype:
        return "GEMM requires matching fp16/bf16/fp32 matrices"
    lhs, rhs = a.shape if a else None, b.shape if b else None
    if call.name == "bmm_nt" and b is not None and b.ndim == 3:
        rhs = (rhs[0], rhs[2], rhs[1])
    if reason := gemm_shape_reason(lhs, rhs, batched=batched):
        return reason
    dtype = (a or b).dtype
    if call.name == "bmm_nt" and (lhs[-1] if lhs else rhs[-2]) == 1:
        return "single-product bmm requires signed-zero preservation"
    if matmul_uses_multiply(call.name, lhs, rhs, dtype):
        return None
    return _stride_reason(lhs, rhs, dtype, nt=call.name == "bmm_nt")


def addmm(call: Call):
    spec = AddmmSpec.bind(call.node)
    bias, a, b = (call.inputs[arg] for arg in (spec.bias, spec.mat1, spec.mat2))
    spec.validate_tensors(bias, a, b)
    return _stride_reason(a.shape if a else None, b.shape if b else None, "float32")
