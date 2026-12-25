"""Metadata for supported physical inputs. Never run a user function to obtain shapes."""

from __future__ import annotations

import torch
from torch._subclasses.fake_tensor import FakeTensor

from ..guards import alignment
from ..ir import Spec, Value, reachable
from .rules import FLOATS, INDICES, check

_SLICE_READERS = {"add", "sub", "mul", "div", "relu", "silu", "gelu", "exp", "sqrt", "rsqrt", "square"}
_TRANSPOSE_READERS = {"add", "relu", "transpose", "view"}
TENSOR_TYPES = (torch.Tensor, torch.nn.Parameter, FakeTensor)
_METADATA_METHODS = {"is_contiguous", "is_conj", "is_neg", "is_floating_point", "stride", "storage_offset"}


def describe(x, name, *, partition=False):
    check(type(x) in TENSOR_TYPES, "expected an ordinary tensor input")
    if type(x) is not FakeTensor:
        for field in vars(x):
            if not partition or field in _METADATA_METHODS:
                check(not hasattr(torch.Tensor, field), f"expected standard Tensor.{field} dispatch")
    check(x.layout == torch.strided and not (x.is_neg() or x.is_conj() or x.is_quantized), "expected an ordinary strided tensor")
    shape = tuple(x.shape)
    check(all(type(d) is int and d > 0 for d in shape), "expected static positive dimensions")
    dtype = str(x.dtype).removeprefix("torch.")
    check(dtype in FLOATS | INDICES, "unsupported input dtype")
    transposed = not x.is_contiguous()
    if transposed:
        check(
            len(shape) == 2 and min(shape) > 1 and x.stride() == (1, shape[0]) and x.storage_offset() == 0,
            "expected contiguous storage or a zero-offset dense matrix transpose",
        )
    elif x.storage_offset():
        _require_canonical(x)
    known = not (partition or x.is_meta or type(x) is FakeTensor)
    spec = Spec(shape, dtype, transposed, alignment(x) if known else 4)
    return Value("input", spec, name=name)


def check_read(op, sources, slices):
    for value in sources:
        if value.spec.transpose:
            check(op in _TRANSPOSE_READERS, f"{op} cannot read a transposed input")
        if value in slices:
            check(op in _SLICE_READERS, f"{op} cannot read a nonzero-offset input")


def check_layouts(graph, inputs):
    """Check the actual inputs, including offsets that may change after import."""
    slices = set()
    special = False
    for value, x in zip(graph.inputs, inputs, strict=True):
        spec = value.spec
        if spec.transpose:
            check(x.stride() == (1, spec.shape[0]) and x.storage_offset() == 0, "expected zero-offset matrix transpose")
            special = True
        else:
            check(x.is_contiguous(), "expected contiguous storage")
            if x.storage_offset():
                slices.add(value)
    for value in reachable(graph):
        check_read(value.op, value.parents, slices)
        special |= value.spec.transpose
    if special or slices:
        for value, x in zip(graph.inputs, inputs, strict=True):
            if not value.spec.transpose:
                _require_canonical(x)


def _require_canonical(x):
    stride = 1
    for size, step in zip(reversed(x.shape), reversed(x.stride())):
        check(step == stride, "nonstandard contiguous stride alongside a transposed or sliced input")
        stride *= size
