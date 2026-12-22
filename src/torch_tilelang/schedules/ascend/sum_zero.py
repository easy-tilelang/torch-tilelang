"""Specialize the sign of an all-negative-zero sum to the active Ascend runtime."""

from functools import lru_cache

import torch
from tilelang.ascend import language as T

from ...ops.reduction import SUM_TYPES
from .schedule import UnsupportedScheduleError


@lru_cache(maxsize=256)
def _probe(device, shape, axis, keepdim, mean, src, dst):
    # Padding in the native reduction can introduce +0. Even shapes with the
    # same axis length can use different reduction trees. Cache only the flag.
    with torch.no_grad():
        sample = torch.full(shape, -0.0, dtype=getattr(torch, src), device=device)
        op = torch.mean if mean else torch.sum
        result = op(sample, dim=axis, keepdim=keepdim, dtype=getattr(torch, dst))
        count = result.signbit().sum().item()
        if count not in (0, result.numel()):
            raise UnsupportedScheduleError("Native reduction uses different zero signs across output positions")
        return count != 0


def preserve_negative_zero(block, device, shape, axis, keepdim, mean=False, *, default=False):
    """Offline schedules and non-Torch reductions keep their original identity."""
    types = block.annotations.get(SUM_TYPES)
    if types is None or device is None:
        return default
    if device == "npu":
        device = torch.device("npu", torch.npu.current_device())
    return _probe(device, shape, axis, keepdim, mean, *map(str, types))


def differs_from_negative_zero(value):
    return T.if_then_else(T.reinterpret(value, "uint32") == T.uint32(0x80000000), T.float32(0), T.float32(1))


def restore_sum(value, other):
    return T.reinterpret(T.if_then_else(other == 0, T.uint32(0x80000000), T.reinterpret(value, "uint32")), "float32")
