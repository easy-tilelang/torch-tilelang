"""Check matrix input constraints during partitioning with metadata only."""

import pytest
import torch
from tilelang import tvm

from tests.unit._helpers import _cpu_backend, _plan_from_shapes
from torch_tilelang import fx_to_relax


def test_single_column_gemm_partition_does_not_require_cube_padding(monkeypatch):
    get_global_func = tvm.get_global_func

    def without_padding(name, *args, **kwargs):
        if name == "tl.transform.AscendInsertOOBPadding":
            return None
        return get_global_func(name, *args, **kwargs)

    monkeypatch.setattr(tvm, "get_global_func", without_padding)
    _, _, report = _plan_from_shapes(monkeypatch, lambda a, b: a @ b, ((3, 257), (257, 1)), torch.float32)
    assert len(report.partitions) == 1


@pytest.mark.parametrize(
    "fn,shapes",
    [
        pytest.param(lambda a, b: torch.mm(a, b), ((2, 2**29), (2**29, 2)), id="left"),
        pytest.param(lambda a, b: torch.mm(mat2=b, input=a), ((2, 2), (2, 2**29)), id="right"),
        pytest.param(lambda a, b: a.bmm(b), ((1, 2, 2), (1, 2, 2**29)), id="batched"),
        pytest.param(lambda a, b: torch.nn.functional.linear(a, b), ((2, 2**29), (2, 2**29)), id="linear"),
        pytest.param(lambda z, a, b: torch.addmm(mat2=b, input=z, mat1=a), ((2,), (2, 2**29), (2**29, 2)), id="addmm"),
        pytest.param(lambda z, a, b: torch.addmm(z, a, b, beta=0), ((1,), (1, 2), (2, 2**29)), id="addmm-zero-beta"),
    ],
)
def test_gemm_dma_rejects_fp32_row_before_compilation(monkeypatch, fn, shapes):
    _, _, report = _plan_from_shapes(monkeypatch, fn, shapes, torch.float32)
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
    _, _, report = _plan_from_shapes(monkeypatch, model, shapes, torch.float32)
    assert len(report.partitions) == int(not wide_k)
    if wide_k:
        assert any("row stride" in node.reason for node in report.native_nodes)


def test_gemm_dma_overflow_keeps_neighboring_region(monkeypatch):
    def model(x, w):
        return torch.relu(x) @ w

    _, _, report = _plan_from_shapes(monkeypatch, model, ((2, 2), (2, 2**29)), torch.float32)
    (part,) = report.partitions
    assert not report.fallback_reason
    assert part.node_names == ("relu",)
    (native,) = report.native_nodes
    assert "row stride" in native.reason


# A native predecessor must not hide a matrix storage restriction.
@pytest.mark.parametrize(
    "fn,shapes,reason",
    [
        pytest.param(lambda c, a, b: torch.addmm(c.relu(), a, b), ((1,), (1, 2**29), (2**29, 1)), "row stride", id="addmm-input"),
        pytest.param(lambda c, a, b: torch.addmm(c.abs(), a, b).relu(), ((1,), (1, 2), (2, 2**29)), "row stride", id="addmm-bias"),
        pytest.param(lambda c, a, b: torch.addmm(c, a.abs(), b).relu(), ((1,), (1, 2**29), (2**29, 1)), "row stride", id="implied-k"),
        pytest.param(lambda c, a, b: torch.addmm(c.abs(), a, b).relu(), ((1,), (2**16, 1), (1, 2**15)), "element limit", id="product"),
        pytest.param(lambda a, b: a.abs().mm(b).relu(), ((1, 2), (2, 2**29)), "row stride", id="right"),
        pytest.param(lambda a, b: a.mm(b.abs()).relu(), ((1, 2**29), (2**29, 1)), "row stride", id="left"),
        pytest.param(lambda a, b: a.bmm(b.abs()).relu(), ((2, 2**20, 2**10), (2, 2**10, 1)), "element limit", id="batch"),
        pytest.param(
            lambda c, a, b: torch.nn.functional.linear(a, b, c.abs()).relu(), ((1,), (1, 2**29), (1, 2**29)), "row stride", id="linear-bias"
        ),
        pytest.param(
            lambda a, b: torch.nn.functional.linear(a, b.abs()).relu(), ((1, 1, 2**29), (1, 2**29)), "row stride", id="linear-weight"
        ),
    ],
)
def test_partial_signatures_reject_known_matrix_limits(monkeypatch, fn, shapes, reason):
    args = tuple(torch.empty(shape, device="meta") for shape in shapes)
    run = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(fn), args)
    (part,) = run.graph_report.partitions
    assert part.targets == ("relu",)
    assert any(reason in node.reason for node in run.graph_report.native_nodes)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_linear_bias_after_native_op_uses_physical_weight_stride(monkeypatch, dtype):
    n = 2**31 // dtype.itemsize
    args = tuple(torch.empty(shape, device="meta", dtype=dtype) for shape in ((1, 1), (n, 1), (n,)))
    gm = torch.fx.symbolic_trace(lambda a, w, b: torch.nn.functional.linear(a, w, b.abs()))
    report = _cpu_backend(monkeypatch)(gm, args).graph_report
    assert len(report.partitions) == 1 and report.partitions[0].node_names == ("linear",)


@pytest.mark.parametrize(
    "dtype,bias_size",
    [
        (torch.float32, 2**29),
        (torch.float32, 1),
        (torch.float16, None),
        (torch.bfloat16, None),
    ],
)
def test_gemm_dma_linear_uses_physical_weight_directly(monkeypatch, dtype, bias_size):
    n = 2**31 // dtype.itemsize
    shapes = ((1, 1), (n, 1))
    if bias_size is None:

        def model(x, w):
            return torch.nn.functional.linear(x, w)
    else:
        shapes += ((bias_size,),)

        def model(x, w, bias):
            return torch.nn.functional.linear(x, w, bias)

    gm, inputs, report = _plan_from_shapes(monkeypatch, model, shapes, dtype)
    assert len(report.partitions) == 1
    mod = fx_to_relax(gm, inputs)
    assert "transpose" not in mod
    assert mod["matmul"].attrs["tl.graph_schedule"] == "outer_product"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("batched", [False, True])
def test_gemm_dma_singleton_k_matches_lowering(monkeypatch, dtype, batched):
    n = 2**31 // dtype.itemsize
    batch = (1,) if batched else ()
    fn = (lambda a, b: torch.bmm(a, b)) if batched else (lambda a, b: a @ b)
    shapes = ((*batch, 1, 1), (*batch, 1, n))
    gm, inputs, report = _plan_from_shapes(monkeypatch, fn, shapes, dtype)
    assert len(report.partitions) == 1
    mod = fx_to_relax(gm, inputs)
    assert mod["bmm" if batched else "matmul"].attrs["tl.graph_schedule"] == "outer_product"
    partial = torch.fx.symbolic_trace(lambda a, b: fn(a.abs(), b))
    assert len(_cpu_backend(monkeypatch)(partial, inputs).graph_report.partitions) == 1
