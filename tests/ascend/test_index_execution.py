"""Check live paired indices across actual Ascend launches."""

import operator

import pytest
import torch

import tilelang.testing
from torch_tilelang import build_runner, fx_to_relax
from torch_tilelang.fx_ops import bmm_nt

from tests.ascend.test_backend import _capture_backend, _config


@tilelang.testing.requires_ascend
def test_host_index_outputs_preserve_identity_and_storage():
    def gather(x, i, j):
        return x[:, i, j], i, i.reshape(-1)

    x = torch.arange(24, device="npu", dtype=torch.float32).view(2, 3, 4)
    i, j = torch.tensor([0, 2]), torch.tensor([0, -1])
    args = x, i, j
    runner = build_runner(fx_to_relax(torch.fx.symbolic_trace(gather), args), _config("ascend", "tvm_ffi"))
    for first in (0, 1):
        expected = gather(*args)
        actual = runner(*args)
        torch.testing.assert_close(actual, expected, check_stride=True)
        _, original, view = actual
        assert original is i and view is not i and view.data_ptr() == i.data_ptr()
        view[0] = first + 1
        assert i[0] == first + 1


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("fusion", ["off", "profile"])
@pytest.mark.parametrize("policy", ["ordered", "conservative"])
def test_cached_gather_wraps_negative_indices(fusion, policy):
    def model(x, i, j):
        return x[:, i, j]

    torch._dynamo.reset()
    backend, reports = _capture_backend(_config("ascend", "tvm_ffi", partition_policy=policy, fusion=fusion))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    x = torch.arange(12, dtype=torch.float32, device="npu").view(1, 3, 4)
    i, j = (torch.ones(1, dtype=torch.int64, device="npu") for _ in range(2))
    with torch.inference_mode():
        assert compiled(x, i, j).item() == 5
        j.fill_(-1)
        assert compiled(x, i, j).item() == 7
        i.fill_(-3)
        j.fill_(-4)
        assert compiled(x, i, j).item() == 0
        i.fill_(3)
        with pytest.raises(IndexError, match="dimension 1"):
            compiled(x, i, j)
        i.fill_(-1)
        assert compiled(x, i, j).item() == 8
    (report,) = reports
    (part,) = report.partitions
    assert not report.native_nodes and not part.fallback_calls
    assert part.compiled and part.compiled_calls == 5 and part.kernel_count == 1


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("dot", [False, True])
@pytest.mark.parametrize("row_dtype,col_dtype", [(torch.int32, torch.int64), (torch.int64, torch.int32)])
def test_live_index_boundaries_and_recovery(dot, row_dtype, col_dtype):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    data = [torch.randn(2, 3, 8 if dot else 5, device="npu")]
    if dot:
        x = graph.call_function(bmm_nt, (x, graph.placeholder("y")))
        data.append(torch.randn(2, 5, 8, device="npu"))
    i, j = graph.placeholder("i"), graph.placeholder("j")
    graph.output(graph.call_function(operator.getitem, (x, (slice(None), i, j))))
    gm = torch.fx.GraphModule({}, graph)
    i = torch.tensor([-3, 1, -1, 1], device="npu", dtype=row_dtype)
    j = torch.tensor([-5, -1, 4, -1], device="npu", dtype=col_dtype)
    args = (*data, i, j)
    runner = build_runner(fx_to_relax(gm, args, fuse_gather=dot), _config("ascend", "tvm_ffi"))
    assert runner.kernel_count == 1
    reference = gm(*(arg.cpu() for arg in args))
    torch.testing.assert_close(runner(*args).cpu(), reference, rtol=1e-4, atol=1e-5)
    for index, extent in ((i, 3), (j, 5)):
        for bad in (-extent - 1, extent):
            index[-1] = bad
            with pytest.raises(IndexError):
                runner(*args)
            index[-1] = -1
            expected = gm(*(arg.cpu() for arg in args))
            torch.testing.assert_close(runner(*args).cpu(), expected, rtol=1e-4, atol=1e-5)


@tilelang.testing.requires_ascend
def test_invalid_first_call_does_not_poison_cached_gather():
    def model(x, i, j):
        return x[:, i, j]

    torch._dynamo.reset()
    backend, reports = _capture_backend(_config("ascend", "tvm_ffi", partition_policy="ordered"))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    args = (torch.arange(12, device="npu", dtype=torch.float32).view(1, 3, 4),
            torch.tensor([1], device="npu"), torch.tensor([4], device="npu"))
    with torch.inference_mode():
        with pytest.raises(IndexError, match="dimension 2"):
            compiled(*args)
        args[-1].fill_(-1)
        assert compiled(*args).item() == 7
    (report,) = reports
    (part,) = report.partitions
    assert part.compiled and not part.fallback_calls


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("policy", ["ordered", "conservative"])
def test_cached_zero_beta_keeps_gather_errors_without_launching_gather(policy):
    def model(x, i, j, a, b):
        return torch.addmm(x[:, i, j], a, b, beta=0)

    torch._dynamo.reset()
    backend, reports = _capture_backend(_config("ascend", "tvm_ffi", partition_policy=policy))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    args = (torch.ones(3, 4, 5, device="npu"), torch.tensor([1, 2, 3], device="npu"),
            torch.tensor([1, 2, 3], device="npu"), torch.eye(3, device="npu"), torch.eye(3, device="npu"))
    with torch.inference_mode():
        torch.testing.assert_close(compiled(*args), model(*args))
        (report,) = reports
        (part,) = report.partitions
        assert part.kernel_count == 1 and not report.native_nodes and not part.fallback_calls
        args[1][1] = 4
        with pytest.raises(IndexError):
            compiled(*args)
        args[1][1] = 0
        torch.testing.assert_close(compiled(*args), model(*args))
        assert part.compiled_calls == 3
