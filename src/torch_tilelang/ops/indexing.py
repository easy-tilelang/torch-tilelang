"""Paired advanced indexing, including its fused batched dot product."""

from typing import NamedTuple

from tvm import te, tirx

from ..errors import UnsupportedGraphError
from .matching import FLOAT_DTYPES, INDEX_DTYPES, match_buffers, matches_te


def validate_pair(data, first, second):
    """Check known roles at planning and all three tensor specs at import."""
    if data is not None and (data.ndim != 3 or str(data.dtype) not in FLOAT_DTYPES):
        raise UnsupportedGraphError("Paired indexing requires a rank-3 floating point tensor")
    if any(v.ndim != 1 or str(v.dtype) not in INDEX_DTYPES for v in (first, second) if v is not None):
        raise UnsupportedGraphError("Paired indexing requires int32 or int64 vectors")
    if first is None or second is None:
        return
    if int(first.shape[0]) != int(second.shape[0]) or int(first.shape[0]) <= 0:
        raise UnsupportedGraphError("Paired indexing requires nonempty index vectors of equal length")


def normalize_index(index, extent):
    """Wrap a checked Python index exactly once, in the address arithmetic dtype."""
    value = index.astype("int64")
    return tirx.Select(value < 0, value + extent, value)


def gather(z, ii, jj):
    batch, rows, cols = map(int, z.shape)

    def compute(b, t):
        return z[b, normalize_index(ii[t], rows), normalize_index(jj[t], cols)]

    return te.compute((batch, int(ii.shape[0])), compute, name="getitem")


def indexed_dot(a, b, ii, jj):
    batch, rows, width = map(int, a.shape)
    cols, count = int(b.shape[1]), int(ii.shape[0])
    k = te.reduce_axis((0, width), "k")

    def compute(row, t):
        i = normalize_index(ii[t], rows)
        j = normalize_index(jj[t], cols)
        return te.sum(a[row, i, k] * b[row, j, k], axis=k)

    return te.compute((batch, count), compute, name="indexed_dot")


_INDICES = (1, INDEX_DTYPES)


def match_gather(func):
    buffers = match_buffers(func, (3, FLOAT_DTYPES), _INDICES, _INDICES, (2, FLOAT_DTYPES))
    if buffers is None:
        return None
    _, first, second, _ = buffers
    if int(first.shape[0]) != int(second.shape[0]) or not matches_te(func, gather):
        return None
    return buffers


def match_indexed_dot(func):
    marker = func.attrs.get("tl.indexed_dot") if func.attrs is not None else None
    if not isinstance(marker, (int, tirx.IntImm)) or int(marker) != 1:
        return None
    operand = (3, ("float32",))
    buffers = match_buffers(func, operand, operand, _INDICES, _INDICES, (2, ("float32",)))
    if buffers is None:
        return None
    x, y, ii, jj, _ = buffers
    if any(int(x.shape[d]) != int(y.shape[d]) for d in (0, 2)) or int(ii.shape[0]) != int(jj.shape[0]):
        return None
    return buffers if matches_te(func, indexed_dot) else None


class IndexBound(NamedTuple):
    """An index operand and its logical dimension in the indexed tensor."""

    operand: int
    axis: int
    extent: int


def index_bounds(func) -> tuple[IndexBound, ...]:
    """Derive bounds from the same verified ABI and computation used by schedules."""
    if buffers := match_gather(func):
        _, rows, cols = map(int, buffers[0].shape)
        return IndexBound(1, 1, rows), IndexBound(2, 2, cols)
    if buffers := match_indexed_dot(func):
        x, y = buffers[:2]
        return IndexBound(2, 1, int(x.shape[1])), IndexBound(3, 2, int(y.shape[1]))
    return ()
