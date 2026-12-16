"""Logical matrix constraints and the physical rows used by the Ascend baseline."""

import math

import torch

from ..compat.tilelang import gemm_stride_reason
from ..fx_ops import (
    AddmmSpec, batched_linear_reason, gemm_shape_reason, has_default_matmul_output, linear_args, linear_uses_nt,
    matmul_args, matmul_uses_multiply,
)
from .core import Call


def _stride_reason(lhs, rhs, dtype):
    return gemm_stride_reason(lhs, rhs, getattr(torch, dtype).itemsize)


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
    if x is None or w is None:
        return None
    if x.dtype != w.dtype or (b is not None and b.dtype != x.dtype):
        return "linear requires matching operand dtypes"
    if x.ndim > 2:
        if reason := batched_linear_reason(x, w):
            return reason
        return _stride_reason((math.prod(x.shape[:-1]), x.shape[-1]), w.shape, x.dtype)
    if reason := gemm_shape_reason(x.shape, w.shape[::-1], batched=False):
        return reason
    if bias is not None and b is None:
        return None
    # Generic Relax linear materializes a transposed weight before the GEMM.
    rhs = w.shape if linear_uses_nt(x, w, b) else w.shape[::-1]
    return _stride_reason(x.shape, rhs, x.dtype)


def matmul(call: Call):
    if not has_default_matmul_output(call.node):
        return "GEMM requires the default output dtype and a fresh output"
    a, b = (call.inputs.get(arg) for arg in matmul_args(call.node))
    batched = call.name in ("bmm", "bmm_nt")
    rank = 3 if batched else 2
    if any(t is not None and t.ndim != rank for t in (a, b)):
        return f"{call.name} requires two rank-{rank} tensors"
    if reason := call.check_floating():
        return reason
    if a is None or b is None:
        return None
    if a.dtype != b.dtype:
        return "GEMM requires matching fp16/bf16/fp32 matrices"
    rhs = b.shape
    if call.name == "bmm_nt":
        rhs = (rhs[0], rhs[2], rhs[1])
        if a.shape[-1] == 1:
            return "single-product bmm requires signed-zero preservation"
    if reason := gemm_shape_reason(a.shape, rhs, batched=batched):
        return reason
    if matmul_uses_multiply(call.name, a.shape, b.shape, a.dtype):
        return None
    return _stride_reason(a.shape, b.shape, a.dtype)


def addmm(call: Call):
    spec = AddmmSpec.bind(call.node)
    bias, a, b = (call.inputs[arg] for arg in (spec.bias, spec.mat1, spec.mat2))
    if bias and a and b:
        spec.validate_tensors(bias, a, b)
        return _stride_reason(a.shape, b.shape, a.dtype)
    return None
