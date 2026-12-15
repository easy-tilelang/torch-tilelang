"""Capture native calls once, outside the timed region of graph benchmarks."""

from unittest.mock import patch

import torch
from tilelang.jit.kernel import JITKernel


def capture_launches(fn):
    """Keep every physical argument, including all outputs of grouped calls."""
    launches = []
    call = JITKernel.__call__

    def capture(kernel, *args):
        launches.append((kernel, args))
        return call(kernel, *args)

    with patch.object(JITKernel, "__call__", capture):
        result = fn()
    torch.npu.synchronize()
    return launches, result


def preallocated(launches):
    """Replay an already validated sequence with the original ABI buffers."""
    def submit():
        for kernel, args in launches:
            kernel(*args)

    submit.kernel_count = len(launches)
    return submit
