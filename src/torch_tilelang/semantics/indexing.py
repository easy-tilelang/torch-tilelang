"""Concatenation, paired coordinates and segmented lookup."""

from __future__ import annotations

import operator

import torch
from torch.nn import functional as F

from ..ir import Spec, Value
from .rules import INDICES, MAX_ELEMENTS, axis, check, rule, tensor


@rule("cat", torch.cat, torch.concat, torch.concatenate, torch.ops.aten.cat.default, torch.ops.aten.concat.default)
def concat(op, tensors, dim=None, **kwargs):
    if "axis" in kwargs:
        check(dim is None, "multiple concatenation dimensions")
        dim = kwargs.pop("axis")
    check(not kwargs, "unexpected concatenation options")
    check(isinstance(tensors, (list, tuple)) and tensors, "expected a nonempty sequence of tensors")
    first = tensor(tensors[0]).spec
    dim = axis(0 if dim is None else dim, len(first.shape))
    shape = list(first.shape)
    for item in tensors[1:]:
        spec = tensor(item).spec
        check(
            spec.dtype == first.dtype
            and spec.shape[:dim] == first.shape[:dim]
            and spec.shape[dim + 1 :] == first.shape[dim + 1 :]
            and len(spec.shape) == len(first.shape),
            "cat requires the same dtype, rank and non-concatenated dimensions",
        )
        shape[dim] += spec.shape[dim]
    return Value(op, Spec(tuple(shape), first.dtype), tuple(tensors), (dim,))


def vector(x):
    spec = tensor(x, INDICES).spec
    check(len(spec.shape) == 1, "expected a nonempty 1-D index vector")
    return spec.size


@rule("gather", operator.getitem, "__getitem__")
def getitem(op, x, key, /):
    check(
        isinstance(key, tuple) and len(key) == 3 and isinstance(key[0], slice) and key[0].start is key[0].stop is key[0].step is None,
        "only x[:, i, j] indexing is supported",
    )
    return paired(x, key[1], key[2])


@rule("gather", torch.ops.aten.index.Tensor)
def index(op, x, key, /):
    check(isinstance(key, (tuple, list)) and len(key) == 3 and key[0] is None, "expected x[:, i, j] indices")
    return paired(x, key[1], key[2])


def paired(x, i, j):
    spec = tensor(x).spec
    check(len(spec.shape) == 3, "paired indexing expects a rank-3 tensor")
    length = vector(i)
    check(vector(j) == length, "paired index vectors must have the same length")
    return Value("gather", Spec((spec.shape[0], length), spec.dtype), (x, i, j))


@rule("bag", F.embedding_bag)
def embedding_bag(
    op,
    input,
    weight,
    offsets=None,
    max_norm=None,
    norm_type=2.0,
    scale_grad_by_freq=False,
    mode="mean",
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=None,
):
    check(
        type(mode) is str and mode == "sum" and max_norm is per_sample_weights is padding_idx is None,
        "only unweighted sum bags without renormalization or padding are supported",
    )
    check(type(include_last_offset) is bool, "expected constant bool include_last_offset")
    check(vector(input) <= MAX_ELEMENTS, "bag indices exceed INT32_MAX")
    count = vector(offsets) - include_last_offset
    spec = tensor(weight).spec
    check(count >= 1 and len(spec.shape) == 2, "expected at least one bag and a rank-2 table")
    return Value(op, Spec((count, spec.shape[1]), spec.dtype), (input, weight, offsets), (include_last_offset,))


# The dispatcher returns four tensors. Only a graph observing just the first
# result can use the sum kernel's single-output ABI.
ATEN_BAGS = (
    torch.ops.aten.embedding_bag.default,
    torch.ops.aten.embedding_bag.padding_idx,
    torch.ops.aten._embedding_bag.default,
    torch.ops.aten._embedding_bag_forward_only.default,
)


def primary_projection(node):
    return (
        node.op == "call_function"
        and node.target is operator.getitem
        and len(node.args) == 2
        and type(node.args[1]) is int
        and node.args[1] == 0
        and not node.kwargs
    )


@rule("bag_tuple", *ATEN_BAGS[:2])
@rule("bag_internal", *ATEN_BAGS[2:])
def aten_bag(
    op,
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=None,
):
    check(type(mode) is int and mode == 0, "expected sum embedding_bag")
    if op == "bag_internal" and type(padding_idx) is int and padding_idx == -1:
        padding_idx = None
    check(type(sparse) is bool and type(scale_grad_by_freq) is bool, "expected bool bag flags")
    return (
        embedding_bag(
            "bag",
            indices,
            weight,
            offsets,
            mode="sum",
            per_sample_weights=per_sample_weights,
            include_last_offset=include_last_offset,
            padding_idx=padding_idx,
        ),
    )
