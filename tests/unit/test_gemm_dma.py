"""Check matrix input constraints during partitioning with metadata only."""

import pytest
import torch
from tilelang import tvm
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from tests.unit.test_runtime import _cpu_backend
from torch_tilelang import GraphConfig, fx_to_relax


def _plan(monkeypatch, fn, shapes, dtype, policy):
    inputs = tuple(torch.empty(shape, device="meta", dtype=dtype) for shape in shapes)
    gm = torch.fx.symbolic_trace(fn)
    FakeTensorProp(gm).propagate(*inputs)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy))(gm, inputs)
    return gm, inputs, run.graph_report


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
def test_single_column_gemm_partition_does_not_require_cube_padding(monkeypatch, policy):
    get_global_func = tvm.get_global_func

    def without_padding(name, *args, **kwargs):
        if name == "tl.transform.AscendInsertOOBPadding":
            return None
        return get_global_func(name, *args, **kwargs)

    monkeypatch.setattr(tvm, "get_global_func", without_padding)
    _, _, report = _plan(monkeypatch, lambda a, b: a @ b, ((3, 257), (257, 1)), torch.float32, policy)
    assert len(report.partitions) == 1


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
@pytest.mark.parametrize("fn,shapes", [
    pytest.param(lambda a, b: torch.mm(a, b), ((2, 2**29), (2**29, 2)), id="left"),
    pytest.param(lambda a, b: torch.mm(mat2=b, input=a), ((2, 2), (2, 2**29)), id="right"),
    pytest.param(lambda a, b: a.bmm(b), ((1, 2, 2), (1, 2, 2**29)), id="batched"),
    pytest.param(lambda a, b: torch.nn.functional.linear(a, b), ((2, 2**29), (2, 2**29)), id="linear"),
    pytest.param(lambda z, a, b: torch.addmm(mat2=b, input=z, mat1=a), ((2,), (2, 2**29), (2**29, 2)), id="addmm"),
    pytest.param(lambda z, a, b: torch.addmm(z, a, b, beta=0), ((1,), (1, 1), (1, 2**29)), id="addmm-one"),
])
def test_gemm_dma_rejects_fp32_row_before_compilation(monkeypatch, policy, fn, shapes):
    _, _, report = _plan(monkeypatch, fn, shapes, torch.float32, policy)
    assert not report.partitions
    if policy == "ordered":
        (native,) = report.native_nodes
        assert "row stride" in native.reason


@pytest.mark.parametrize("wide_k", [True, False])
@pytest.mark.parametrize("batched", [True, False])
def test_gemm_dma_transposed_rhs_uses_physical_width(monkeypatch, batched, wide_k):
    k, n = (2**29, 2) if wide_k else (2, 2**29)
    if batched:
        def model(a, b):
            return torch.bmm(a, b.transpose(1, 2))

        shapes = ((1, 2, k), (1, n, k))
    else:
        def model(a, b):
            return torch.nn.functional.linear(a, weight=b)

        shapes = ((2, k), (n, k))
    _, _, report = _plan(monkeypatch, model, shapes, torch.float32, "ordered")
    assert len(report.partitions) == int(not wide_k)
    if wide_k:
        (native,) = report.native_nodes
        assert "row stride" in native.reason


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
def test_gemm_dma_overflow_keeps_neighboring_region(monkeypatch, policy):
    def model(x, w):
        return torch.relu(x) @ w

    _, _, report = _plan(monkeypatch, model, ((2, 2), (2, 2**29)), torch.float32, policy)
    (part,) = report.partitions
    assert not report.fallback_reason
    if policy == "ordered":
        assert part.node_names == ("relu",)
        (native,) = report.native_nodes
        assert "row stride" in native.reason


@pytest.mark.parametrize("dtype,bias_size,nt", [
    (torch.float32, 2**29, True), (torch.float32, 1, False),
    (torch.float16, None, False), (torch.bfloat16, None, False),
])
def test_gemm_dma_linear_tracks_weight_materialization(monkeypatch, dtype, bias_size, nt):
    n = 2**31 // dtype.itemsize
    shapes = ((1, 1), (n, 1))
    if bias_size is None:
        def model(x, w):
            return torch.nn.functional.linear(x, w)
    else:
        shapes += ((bias_size,),)

        def model(x, w, bias):
            return torch.nn.functional.linear(x, w, bias)

    gm, inputs, report = _plan(monkeypatch, model, shapes, dtype, "ordered")
    names = {s.name_hint for s in fx_to_relax(gm, inputs).functions}
    assert ("linear_nt" in names) == nt
    assert bool(report.partitions) == nt
    if not nt:
        assert "transpose" in names
        (native,) = report.native_nodes
        assert "row stride" in native.reason


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("batched", [False, True])
def test_gemm_dma_singleton_k_matches_lowering(monkeypatch, dtype, batched):
    n = 2**31 // dtype.itemsize
    batch = (1,) if batched else ()
    fn = (lambda a, b: torch.bmm(a, b)) if batched else (lambda a, b: a @ b)
    shapes = ((*batch, 1, 1), (*batch, 1, n))
    gm, inputs, report = _plan(monkeypatch, fn, shapes, dtype, "ordered")
    names = {s.name_hint for s in fx_to_relax(gm, inputs).functions}
    multiply = batched or dtype == torch.float16
    assert ("multiply" in names) == multiply
    assert bool(report.partitions) == multiply
    if not multiply:
        (native,) = report.native_nodes
        assert "row stride" in native.reason
