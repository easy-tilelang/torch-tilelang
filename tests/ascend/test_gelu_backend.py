"""Check BF16 exact GELU and the complete feed-forward graph on both Ascend targets."""

import pytest
import torch

import tilelang.testing
from scripts.transformer_workloads import make_workload
from tests.ascend.test_backend import _BACKENDS, _assert_graph_kernels, _capture_backend, _capture_kernels, _config


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize(
    "model,policy",
    [
        (lambda x: torch.nn.functional.gelu(x, approximate="none"), "ordered"),
        (torch.nn.GELU(), "conservative"),
        (lambda x: torch.ops.aten.gelu.default(x), "ordered"),
    ],
    ids=["functional", "module", "aten"],
)
def test_exact_bf16_gelu_is_one_kernel(model, policy, target, execution_backend, monkeypatch):
    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend, partition_policy=policy))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)

    activation = torch.randn(128, 1024, generator=torch.Generator().manual_seed(3)).bfloat16()
    # Reuse the compiled FFN activation shape with every BF16 bit pattern,
    # including the negative tail, subnormal inputs, both infinities and NaNs.
    all_bits = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    for values in (activation, all_bits.repeat(2).reshape_as(activation)):
        x = values.to("npu")
        expected, actual = model(x).cpu(), compiled(x).cpu()
        assert actual.dtype == expected.dtype == torch.bfloat16
        torch.testing.assert_close(actual.float(), expected.float(), rtol=0.01, atol=0, equal_nan=True)
        zeros = expected == 0
        assert torch.equal(actual[zeros].view(torch.int16), expected[zeros].view(torch.int16))

    _assert_graph_kernels(reports, kernels, execution_backend, set())
    (partition,) = reports[0].partitions
    assert partition.kernel_count == 1


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
def test_ffn_keeps_gelu_and_both_gemms_in_one_partition(target, execution_backend, monkeypatch):
    torch._dynamo.reset()
    case = make_workload("ffn", device="npu", dtype=torch.bfloat16, seed=0)
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend, partition_policy="ordered", fusion="off"))
    compiled = torch.compile(case.model, backend=backend, fullgraph=True, dynamic=False)
    for inputs in (case.inputs, case.second_inputs):
        torch.testing.assert_close(compiled(*inputs), case.model(*inputs), rtol=0.02, atol=0.02)

    _assert_graph_kernels(reports, kernels, execution_backend, {"gemm"})
    (partition,) = reports[0].partitions
    ops = [target.removesuffix(".default").rsplit(".", 1)[-1] for target in partition.targets]
    assert ops.count("gelu") == 1
    assert ops.count("matmul") + ops.count("mm") == 2
