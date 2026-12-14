"""Checks for schedules that replace an entire PrimFunc with a new computation."""

from __future__ import annotations

from tilelang import tvm
from tvm import te, tirx

from ...layout import KERNEL_ALIGNMENT_ATTR, TIR_TRANSPOSE_ATTR

FLOAT_DTYPES = ("float16", "bfloat16", "float32")
INDEX_DTYPES = ("int32", "int64")


def match_buffers(func: tirx.PrimFunc, *signature: tuple[int, tuple[str, ...]]) -> tuple[tirx.Buffer, ...] | None:
    """Check the ordered (rank, dtypes) ABI before building a reference TE."""
    if len(func.params) != len(signature):
        return None
    buffers = []
    for param, (rank, dtypes) in zip(func.params, signature):
        buf = func.buffer_map.get(param)
        if buf is None or buf.scope() != "global" or str(buf.dtype) not in dtypes:
            return None
        if len(buf.shape) != rank or not all(isinstance(n, tirx.IntImm) and int(n) > 0 for n in buf.shape):
            return None
        if buf.axis_separators or buf.strides or not isinstance(buf.elem_offset, tirx.IntImm) or int(buf.elem_offset):
            return None
        buffers.append(buf)
    return tuple(buffers)


def _computation(func):
    # Ignore function-level dispatch metadata, retaining the entire buffer map,
    # parameter order, loop domains, block annotations and computation body.
    return tirx.PrimFunc(func.params, func.body, func.ret_type, func.buffer_map)


def matches_te(func: tirx.PrimFunc, compute, *, num_outputs: int = 1) -> bool:
    """Match the whole body against the importer's TE after checking its ABI.

    The output buffers are last in Relax's call_tir ABI. Build fresh placeholders
    in that exact order, even when two arguments have identical shapes.
    """
    if not 0 < num_outputs < len(func.params):
        return False
    if func.attrs is not None and (
        KERNEL_ALIGNMENT_ATTR in func.attrs or TIR_TRANSPOSE_ATTR in func.attrs or func.attrs.get("tirx.is_scheduled")
    ):
        return False
    buffers = [func.buffer_map[p] for p in func.params]
    inputs = [te.placeholder(b.shape, b.dtype, name=b.name) for b in buffers[:-num_outputs]]
    outputs = compute(*inputs)
    if isinstance(outputs, te.Tensor):
        outputs = [outputs]
    if len(outputs) != num_outputs:
        return False
    index_dtype = next((str(dim.dtype) for b in buffers for dim in b.shape), None)
    # Relax emits an explicit index dtype. Direct TE callers can leave it
    # unspecified, preserving mixed-width index expressions in the body.
    actual = _computation(func)
    index_dtypes = (index_dtype, None) if index_dtype else (None,)
    for dtype in index_dtypes:
        canonical = te.create_prim_func([*inputs, *outputs], dtype)
        if tvm.ir.structural_equal(actual, _computation(canonical)):
            return True
    return False
