"""Revisit cached plans with new inputs on Ascend."""

from itertools import product

import pytest
import torch

import tilelang.testing
from torch_tilelang import make_backend


@tilelang.testing.requires_ascend
def test_restored_gather_plan_rechecks_mutated_indices():
    gm = torch.fx.symbolic_trace(lambda x, i: x[:, i, i])
    x = torch.arange(24, device="npu", dtype=torch.float32).reshape(2, 3, 4)
    i = torch.tensor([0, 1], device="npu")
    run = make_backend()(gm, (x, i))
    torch.testing.assert_close(run(x, i), gm(x, i))
    part, = run.graph_report.partitions
    first = part.fusion_decision
    assert first is not None
    j = torch.tensor([1], device="npu")
    torch.testing.assert_close(run(x, j), gm(x, j))
    assert part.fusion_decision is not first
    i.fill_(3)
    with pytest.raises(IndexError, match="dimension 1"):
        run(x, i)
    assert part.compiled and part.fusion_decision is first
    i.fill_(-1)
    torch.testing.assert_close(run(x, i), gm(x, i))


@tilelang.testing.requires_ascend
def test_restored_slice_plans_record_new_inputs_on_consumer_stream(monkeypatch):
    def slices():
        x, y = (torch.randn(136, dtype=torch.bfloat16, device="npu") for _ in range(2))
        return [(x[i:i + 128], y[j:j + 128]) for i, j in product((0, 1, 4), repeat=2)]

    examples = slices()
    gm = torch.fx.symbolic_trace(lambda x, y: x + y)
    run = make_backend()(gm, examples[0])
    part, = run.graph_report.partitions
    reports = []
    for args in examples:
        torch.testing.assert_close(run(*args), gm(*args), check_stride=True)
        assert part.compiled and len(part.kernels) == 1
        reports.append(part.kernels)

    # Observe allocator registration directly instead of racing address reuse.
    registered = []
    record_stream = torch.Tensor.record_stream

    def observe(value, stream):
        registered.append((value.data_ptr(), stream))
        return record_stream(value, stream)

    monkeypatch.setattr(torch.Tensor, "record_stream", observe)
    inputs = slices()
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    outputs = []
    with torch.npu.stream(stream):
        for args, kernels in zip(inputs, reports, strict=True):
            outputs.append(run(*args))
            assert part.kernels is kernels
    torch.npu.current_stream().wait_stream(stream)
    assert registered == [(v.data_ptr(), stream) for args in inputs for v in args]
    for args, output in zip(inputs, outputs, strict=True):
        torch.testing.assert_close(output, gm(*args), check_stride=True)
