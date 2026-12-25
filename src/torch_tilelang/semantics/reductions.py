"""Single-axis reductions and normalizations."""

from __future__ import annotations

from math import prod

import torch
from torch.nn import functional as F

from ..ir import Spec, Value
from .rules import MAX_ELEMENTS, axis, cast, check, floating_dtype, rule, tensor, view

aten = torch.ops.aten


@rule("sum", torch.sum, "sum", aten.sum.default, aten.sum.dim_IntList)
@rule("mean", torch.mean, "mean", aten.mean.default, aten.mean.dim)
def reduce(op, x, /, dim=None, keepdim=False, *, dtype=None):
    return reduction(op, x, dim, keepdim, dtype)


@rule("amax", torch.amax, "amax", aten.amax.default)
def amax(op, x, /, dim=None, keepdim=False):
    return reduction(op, x, dim, keepdim, None)


@rule("softmax", torch.softmax, F.softmax, "softmax", aten.softmax.int)
def softmax(op, x, /, dim, *, dtype=None, _stacklevel=3):
    check(type(dim) is int, "softmax requires an explicit axis")
    return reduction(op, x, dim, True, dtype)


def reduction(op, x, dim, keepdim, dtype, *, normalize=False):
    check(type(keepdim) is bool, "expected constant bool keepdim")
    if isinstance(dim, (tuple, list)):
        check(len(dim) <= 1, "only single-axis reduction is supported")
        dim = dim[0] if dim else None
    x = tensor(x)
    shape = x.spec.shape
    rank = len(shape)
    check(rank >= 1 and x.spec.size <= MAX_ELEMENTS, "reduction requires a non-scalar input of at most 2^31-1 elements (32-bit indexing)")
    dim = axis(0 if dim is None and rank == 1 else dim, rank)
    check(
        dim == rank - 1 or (dim == rank - 2 and (rank == 3 or (op == "sum" and (rank >= 4 or normalize)))),
        f"unsupported {op} axis {dim} for rank {rank}",
    )
    check(op != "mean" or rank > 1 or keepdim, "mean on a vector requires keepdim=True")
    if dtype is not None:
        x = cast(x, floating_dtype(dtype))
    if op != "softmax":
        shape = shape[:dim] + ((1,) if keepdim else ()) + shape[dim + 1 :]
    return Value(op, Spec(shape, x.spec.dtype), (x,), (dim, keepdim))


@rule("rms_norm", F.rms_norm, torch.rms_norm, aten.rms_norm.default)
def rms_norm(op, input, normalized_shape, weight=None, eps=None):
    x = tensor(input)
    shape = x.spec.shape
    check(shape and x.spec.size <= MAX_ELEMENTS, "RMSNorm requires a non-scalar input of at most 2^31-1 elements (32-bit indexing)")
    check(
        isinstance(normalized_shape, (list, tuple))
        and len(normalized_shape) == 1
        and type(normalized_shape[0]) is int
        and normalized_shape[0] == shape[-1],
        "RMSNorm width must match the final dimension",
    )
    args = (x,)
    if weight is not None:
        check(tensor(weight).spec.shape == shape[-1:], "RMSNorm weight must match the last dimension")
        args += (weight,)
    check(eps is None or type(eps) in (int, float), "expected a constant RMSNorm epsilon")
    eps = torch.finfo(torch.float32).eps if eps is None else float(eps)
    return Value(op, Spec(shape, x.spec.dtype), args, (eps,))


def offline_reduction(rule, target, args, kwargs, fuse_normalization):
    """Additional offline signatures reducible to the same single-axis kernels."""
    x, *rest = args
    if rule.op == "softmax":
        if target is torch.softmax and len(rest) == 2:
            check("dtype" not in kwargs, "duplicate softmax dtype")
            kwargs["dtype"] = rest[1]
            return softmax(rule.op, x, rest[0], **kwargs)
        if target is F.softmax:
            dim = rest[0] if rest else kwargs.pop("dim", None)
            if len(rest) > 1:
                check(len(rest) <= 3 and type(rest[1]) is int, "invalid softmax stacklevel")
                if len(rest) == 3:
                    check("dtype" not in kwargs, "duplicate softmax dtype")
                    kwargs["dtype"] = rest[2]
            if dim is None:
                shape = x.spec.shape
                if len(shape) == 3:
                    flat = view(x, (1, shape[0], prod(shape[1:])))
                    return view(softmax(rule.op, flat, 1, **kwargs), shape, fresh=True)
                dim = 0 if len(shape) == 1 else 1
            return softmax(rule.op, x, dim, **kwargs)
    else:
        dim = rest[0] if rest else kwargs.get("dim")
        if (dim is None and rule.op in ("sum", "mean") and len(x.spec.shape) > 1) or (isinstance(dim, (list, tuple)) and not dim):
            keepdim = rest[1] if len(rest) > 1 else kwargs.get("keepdim", False)
            kwargs.pop("dim", None)
            result = rule.infer(rule.op, view(x, (1, x.spec.size)), -1, *rest[1:], **kwargs)
            return view(result, (1,) * len(x.spec.shape) if keepdim else (), fresh=True)
        if fuse_normalization and rule.op == "sum" and len(x.spec.shape) == 2:
            # Alternating row/column normalization needs both matrix axes.
            return _matrix_sum(x, *rest, **kwargs)
    return rule.infer(rule.op, *args, **kwargs)


def _matrix_sum(x, /, dim=None, keepdim=False, *, dtype=None):
    return reduction("sum", x, dim, keepdim, dtype, normalize=True)
