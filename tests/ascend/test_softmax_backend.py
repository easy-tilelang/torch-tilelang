"""Exercise the row Softmax schedule through Dynamo on both Ascend targets."""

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
        (lambda x: torch.softmax(input=x, dim=2), "ordered"),
        (lambda x: x.softmax(-1), "conservative"),
        (lambda x: torch.nn.functional.softmax(x, dim=-1, dtype=torch.bfloat16), "ordered"),
        (torch.nn.Softmax(dim=2), "ordered"),
        (lambda x: torch.ops.aten.softmax.int(x, -1), "conservative"),
    ],
    ids=["function", "method", "functional", "module", "aten"],
)
def test_softmax_executes_one_kernel(model, policy, target, execution_backend, monkeypatch):
    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend, partition_policy=policy))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)

    # Use a row count that leaves a partial group of cores. Special values near
    # the batch boundary also check that statistics belong to a single row.
    finite = torch.randn(3, 13, 128, generator=torch.Generator().manual_seed(15)).bfloat16()
    special = finite.clone()
    special[0, -1, -1] = float("nan")
    special[1, 0, 0] = float("inf")
    special[1, 1].fill_(float("-inf"))
    special[1, 2].fill_(float("-inf"))
    special[1, 2, [0, -1]] = 4
    special[1, 3].fill_(float("-inf"))
    special[1, 3, :7] = torch.tensor([0, -40, -80, -86, -87, -88, -100], dtype=torch.bfloat16)
    special[2, -1].fill_(torch.finfo(torch.bfloat16).max)
    special[2, -1, -1] = -torch.finfo(torch.bfloat16).max
    for values in (finite, special):
        values = values.to("npu")
        expected = model(values).cpu()
        actual = compiled(values).cpu()
        torch.testing.assert_close(actual.float(), expected.float(), equal_nan=True, atol=0, rtol=0.02)
        assert actual.dtype == expected.dtype == torch.bfloat16
        zeros = expected == 0
        assert torch.equal(actual[zeros].view(torch.int16), expected[zeros].view(torch.int16))

    _assert_graph_kernels(reports, kernels, execution_backend, {"last_axis_softmax"})
    (partition,) = reports[0].partitions
    assert partition.kernel_count == 1


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
def test_attention_keeps_two_compiled_bmms_and_one_softmax(target, execution_backend, monkeypatch):
    torch._dynamo.reset()
    case = make_workload("attention", device="npu", dtype=torch.bfloat16, seed=0)
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend, partition_policy="ordered", fusion="off"))
    compiled = torch.compile(case.model, backend=backend, fullgraph=True, dynamic=False)
    for inputs in (case.inputs, case.second_inputs):
        torch.testing.assert_close(compiled(*inputs), case.model(*inputs), rtol=0.02, atol=0.02)

    _assert_graph_kernels(reports, kernels, execution_backend, {"batched_gemm", "last_axis_softmax"})
    (partition,) = reports[0].partitions
    assert partition.kernel_count == 8
    targets = [name.rsplit(".", 1)[-1] for name in partition.targets]
    assert targets.count("bmm") == 2 and targets.count("softmax") == 1
    rules = [kernel.prim_func.attrs.get("tl.graph_schedule") for kernel in kernels]
    assert rules.count("last_axis_softmax") == 1 and rules.count("batched_gemm") == 2


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("width", [128, 256, 512, 1024])
def test_fp32_softmax_multi_lane_rows(width, target, execution_backend, monkeypatch):
    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend, partition_policy="ordered"))
    compiled = torch.compile(lambda x: x.softmax(-1), backend=backend, fullgraph=True, dynamic=False)
    x = torch.randn(2, 17, width, generator=torch.Generator().manual_seed(17), device="cpu")
    for special in (False, True):
        if special:
            x[0, -1, -1] = float("nan")
            x[1, 0, 0] = float("inf")
            x[1, 1].fill_(float("-inf"))
            x[1, 2, 1:] = float("-inf")
        value = x.to("npu")
        torch.testing.assert_close(compiled(value).cpu(), x.softmax(-1), equal_nan=True, atol=1e-7, rtol=1e-5)
    _assert_graph_kernels(reports, kernels, execution_backend, {"last_axis_softmax"})
    assert reports[0].partitions[0].kernel_count == 1
