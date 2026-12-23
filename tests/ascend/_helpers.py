"""Shared helpers for Ascend graph, kernel, and numerical tests."""

import torch
from torch_tilelang import make_backend
from tvm import te, tirx

from tests.ascend._targets import assert_kernel_backends


def _capture_backend(config=None):
    reports = []
    backend = make_backend(config)

    def capture(gm, inputs, **kwargs):
        runner = backend(gm, inputs, **kwargs)
        reports.append(runner.graph_report)
        return runner

    return capture, reports


def _capture_kernels(monkeypatch):
    import torch_tilelang.runtime as runtime

    # Both synchronous and parallel compilation pass through this entry point.
    compile_scheduled = runtime._compile_scheduled
    kernels = []

    def capture(scheduled, config):
        kernel = compile_scheduled(scheduled, config)
        kernels.append(kernel)
        return kernel

    monkeypatch.setattr(runtime, "_compile_scheduled", capture)
    return kernels


def _assert_graph_kernels(reports, kernels, target, expected_rules):
    (report,) = reports
    assert report.partitions and not report.native_nodes
    assert all(part.compiled and part.compiled_calls == 2 and part.fallback_calls == 0 for part in report.partitions)
    rules = {str(kernel.prim_func.attrs.get("tl.graph_schedule")) for kernel in kernels}
    assert expected_rules <= rules
    assert_kernel_backends(kernels, target)


def _assert_exact_values(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    zeros = (actual == 0) & (expected == 0)
    assert torch.equal(torch.signbit(actual)[zeros], torch.signbit(expected)[zeros])


def reduction_program(op="sum", shape=(7, 128), dtype="float16", keepdims=False, dim=-1):
    source = te.placeholder(shape, dtype=dtype, name="input")
    dim %= len(shape)
    axis = te.reduce_axis((0, shape[dim]), name="k")
    out_shape = shape[:dim] + ((1,) if keepdims else ()) + shape[dim + 1:]

    def expression(*indices):
        index = (*indices[:dim], axis, *indices[dim + int(keepdims):])
        return (te.max if op == "max" else te.sum)(source[index], axis=axis)

    reduced = te.compute(out_shape, expression, name="reduced")
    output = (
        te.compute(out_shape, lambda *indices: reduced[indices] / tirx.const(shape[dim], dtype), name="mean") if op == "mean" else reduced
    )
    return te.create_prim_func([source, output])
