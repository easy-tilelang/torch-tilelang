"""Check matrix input constraints during partitioning with metadata only."""

import pytest
import torch
from tilelang import tvm
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from tests.unit.test_runtime import _cpu_backend
from torch_tilelang import fx_to_relax


def _plan(monkeypatch, fn, shapes, dtype):
    inputs = tuple(torch.empty(shape, device="meta", dtype=dtype) for shape in shapes)
    gm = torch.fx.symbolic_trace(fn)
    FakeTensorProp(gm).propagate(*inputs)
    run = _cpu_backend(monkeypatch)(gm, inputs)
    return gm, inputs, run.graph_report


def test_single_column_gemm_partition_does_not_require_cube_padding(monkeypatch):
    get_global_func = tvm.get_global_func

    def without_padding(name, *args, **kwargs):
        if name == "tl.transform.AscendInsertOOBPadding":
            return None
        return get_global_func(name, *args, **kwargs)

    monkeypatch.setattr(tvm, "get_global_func", without_padding)
    _, _, report = _plan(monkeypatch, lambda a, b: a @ b, ((3, 257), (257, 1)), torch.float32)
    assert len(report.partitions) == 1


@pytest.mark.parametrize("fn,shapes", [
    pytest.param(lambda a, b: torch.mm(a, b), ((2, 2**29), (2**29, 2)), id="left"),
    pytest.param(lambda a, b: torch.mm(mat2=b, input=a), ((2, 2), (2, 2**29)), id="right"),
    pytest.param(lambda a, b: a.bmm(b), ((1, 2, 2), (1, 2, 2**29)), id="batched"),
    pytest.param(lambda a, b: torch.nn.functional.linear(a, b), ((2, 2**29), (2, 2**29)), id="linear"),
    pytest.param(lambda z, a, b: torch.addmm(mat2=b, input=z, mat1=a), ((2,), (2, 2**29), (2**29, 2)), id="addmm"),
    pytest.param(lambda z, a, b: torch.addmm(z, a, b, beta=0), ((1,), (1, 1), (1, 2**29)), id="addmm-one"),
])
def test_gemm_dma_rejects_fp32_row_before_compilation(monkeypatch, fn, shapes):
    _, _, report = _plan(monkeypatch, fn, shapes, torch.float32)
    assert not report.partitions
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
    _, _, report = _plan(monkeypatch, model, shapes, torch.float32)
    assert len(report.partitions) == int(not wide_k)
    if wide_k:
        (native,) = report.native_nodes
        assert "row stride" in native.reason


def test_gemm_dma_overflow_keeps_neighboring_region(monkeypatch):
    def model(x, w):
        return torch.relu(x) @ w

    _, _, report = _plan(monkeypatch, model, ((2, 2), (2, 2**29)), torch.float32)
    (part,) = report.partitions
    assert not report.fallback_reason
    assert part.node_names == ("relu",)
    (native,) = report.native_nodes
    assert "row stride" in native.reason


# abs is outside the inference set, so only the other operands have known signatures.
@pytest.mark.parametrize("fn,shapes,reason", [
    pytest.param(lambda c, a, b: torch.addmm(c.relu(), a, b), ((1,), (1, 2**29), (2**29, 1)), "row stride", id="addmm-input"),
    pytest.param(lambda c, a, b: torch.addmm(c.abs(), a, b).relu(), ((1,), (1, 1), (1, 2**29)), "row stride", id="addmm-bias"),
    pytest.param(lambda c, a, b: torch.addmm(c, a.abs(), b).relu(), ((1,), (1, 2**29), (2**29, 1)), "row stride", id="implied-k"),
    pytest.param(lambda c, a, b: torch.addmm(c.abs(), a, b).relu(), ((1,), (2**16, 1), (1, 2**15)), "element limit", id="product"),
    pytest.param(lambda a, b: a.abs().mm(b).relu(), ((1, 2), (2, 2**29)), "row stride", id="right"),
    pytest.param(lambda a, b: a.mm(b.abs()).relu(), ((1, 2**29), (2**29, 1)), "row stride", id="left"),
    pytest.param(lambda a, b: a.bmm(b.abs()).relu(), ((2, 2**20, 2**10), (2, 2**10, 1)), "element limit", id="batch"),
    pytest.param(lambda c, a, b: torch.nn.functional.linear(a, b, c.abs()).relu(),
                 ((1,), (1, 2**29), (1, 2**29)), "row stride", id="linear-bias"),
    pytest.param(lambda a, b: torch.nn.functional.linear(a, b.abs()).relu(),
                 ((1, 1, 2**29), (1, 2**29)), "row stride", id="linear-weight"),
])
def test_partial_signatures_reject_known_matrix_limits(monkeypatch, fn, shapes, reason):
    args = tuple(torch.empty(shape, device="meta") for shape in shapes)
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(fn), args)
    part, = run.graph_report.partitions
    assert part.targets == ("relu",)
    assert any(reason in node.reason for node in run.graph_report.native_nodes)


@pytest.mark.parametrize("dtype,may_compile", [(torch.float16, False), (torch.float32, True)])
def test_unknown_linear_bias_defers_only_possible_nt_layout(monkeypatch, dtype, may_compile):
    n = 2**31 // dtype.itemsize
    args = tuple(torch.empty(shape, device="meta", dtype=dtype) for shape in ((1, 1), (n, 1), (n,)))
    gm = torch.fx.symbolic_trace(lambda a, w, b: torch.nn.functional.linear(a, w, b.abs()))
    report = _cpu_backend(monkeypatch)(gm, args).graph_report
    assert bool(report.partitions) == may_compile
    if not may_compile:
        assert any("row stride" in node.reason for node in report.native_nodes)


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

    gm, inputs, report = _plan(monkeypatch, model, shapes, dtype)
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
    gm, inputs, report = _plan(monkeypatch, fn, shapes, dtype)
    names = {s.name_hint for s in fx_to_relax(gm, inputs).functions}
    multiply = batched or dtype == torch.float16
    assert ("multiply" in names) == multiply
    assert bool(report.partitions) == multiply
    # The right operand alone proves the contraction is a single product.
    partial = torch.fx.symbolic_trace(lambda a, b: fn(a.abs(), b))
    assert bool(_cpu_backend(monkeypatch)(partial, inputs).graph_report.partitions) == multiply
    if not multiply:
        (native,) = report.native_nodes
        assert "row stride" in native.reason
