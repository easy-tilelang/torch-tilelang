"""Matrix precision must survive partitioning and changes to the execution context."""

from enum import IntEnum
from types import SimpleNamespace

import pytest
import torch
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from tests.unit._helpers import _cpu_backend, _trace, kernel_count
from torch_tilelang import UnsupportedGraphError, fx_to_relax, semantics
from torch_tilelang.exchange import read
from torch_tilelang.guards import precision
from torch_tilelang.planning import Policy, plan


@pytest.mark.parametrize(
    "op,shape",
    [
        pytest.param(lambda x, w: x @ w, (4, 4), id="matmul"),
        pytest.param(lambda x, w: x.mm(w), (4, 4), id="mm"),
        pytest.param(lambda x, w: torch.addmm(x, x, w), (4, 4), id="addmm"),
        pytest.param(lambda x, w: torch.nn.functional.linear(x, w), (4, 4), id="linear"),
        pytest.param(lambda x, w: torch.bmm(x, w.transpose(1, 2)), (2, 4, 4), id="bmm-nt"),
    ],
)
def test_implicit_matrix_cast_stays_native(monkeypatch, op, shape):
    # A captured graph can be partitioned outside its original autocast context.
    args = (torch.ones(shape), torch.ones(shape))
    gm = torch.fx.symbolic_trace(op)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        FakeTensorProp(gm).propagate(*args)
    run = _cpu_backend(monkeypatch)(gm, args)
    assert not run.graph_report.partitions
    assert any("dtype" in n.reason for n in run.graph_report.native_nodes)
    with pytest.raises(UnsupportedGraphError, match="dtype"):
        fx_to_relax(gm, args)


def test_matrix_plan_tracks_live_autocast_without_fx_metadata(monkeypatch):
    gm = torch.fx.symbolic_trace(lambda x, w: torch.mm(x, w).float())
    x = torch.eye(4) * 1.003
    w = torch.ones_like(x)
    run = _cpu_backend(monkeypatch)(gm, (x, w))
    torch.testing.assert_close(run(x, w), gm(x, w))
    (part,) = run.graph_report.partitions
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(run(x, w), gm(x, w))
        assert "autocast" in part.fallback_reason
        with pytest.raises(UnsupportedGraphError, match="autocast"):
            fx_to_relax(gm, (x, w))
    torch.testing.assert_close(run(x, w), gm(x, w))
    assert part.compiled_calls == 2 and part.fallback_calls == 1


def test_autocast_only_defers_matrix_inputs_requiring_conversion(monkeypatch):
    gm = torch.fx.symbolic_trace(lambda x: torch.mm(x, x))
    x = torch.eye(4, dtype=torch.bfloat16)
    run = _cpu_backend(monkeypatch)(gm, (x,))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(run(x), gm(x))
    with torch.autocast("cpu", dtype=torch.float16):
        torch.testing.assert_close(run(x), gm(x))
    (part,) = run.graph_report.partitions
    assert part.compiled_calls == part.fallback_calls == 1


def test_explicit_cube_mode_takes_precedence_over_hf32(monkeypatch):
    class Mode(IntEnum):
        KEEP_DTYPE = 0
        USE_HF32 = 3

    options = SimpleNamespace(allow_hf32=True)
    device = SimpleNamespace(type="npu")
    import torch_npu

    monkeypatch.setattr(torch_npu, "npu", SimpleNamespace(matmul=options, CubeMathType=Mode))
    assert not precision(torch.device("cpu"))[0]
    assert precision(device)[0]
    options.cube_math_type = Mode.KEEP_DTYPE
    assert not precision(device)[0]
    options.allow_hf32 = False
    options.cube_math_type = Mode.USE_HF32
    assert precision(device)[0]


@pytest.mark.parametrize(
    "op,shape,dtype,requires_fp32",
    [
        pytest.param(lambda x, w: (x.float() @ w.float()).half(), (4, 4), torch.float16, True, id="internal-fp32"),
        pytest.param(lambda x, w: torch.addmm(x, x, w), (4, 4), torch.float32, True, id="addmm"),
        pytest.param(lambda x, w: torch.nn.functional.linear(x, w).relu(), (4, 4), torch.float32, True, id="linear-relu"),
        pytest.param(lambda x, w: torch.bmm(x, w), (2, 1, 1), torch.float32, True, id="single-product"),
        pytest.param(lambda x, w: x.mm(w).float(), (4, 4), torch.bfloat16, False, id="fp32-accumulation"),
        pytest.param(lambda x, w: (x * w).sum(-1), (4, 4), torch.float32, False, id="elementwise-reduction"),
    ],
)
def test_offline_matmul_precision_survives_lowering_and_fusion(op, shape, dtype, requires_fp32):
    args = tuple(torch.ones(shape, dtype=dtype) for _ in range(2))
    mod = fx_to_relax(torch.fx.symbolic_trace(op), args)
    assert ("float32" in read(mod).matrix_types) == requires_fp32
    _, groups = plan(semantics.trace(torch.fx.symbolic_trace(op), args), Policy(inline=True))
    assert any(v.op in {"mm", "bmm"} and v.spec.dtype == "float32" for g in groups for v in g.nodes) == requires_fp32


def test_indexed_dot_retains_source_matmul_precision():
    args = (torch.ones(2, 3, 8), torch.ones(2, 5, 8), torch.arange(2), torch.arange(2))
    gm = _trace(lambda x, y, i, j: torch.bmm(x, y.transpose(1, 2))[:, i, j], *args)
    mod = fx_to_relax(gm, args, fuse_gather=True)
    assert kernel_count(mod) == 1 and "float32" in read(mod).matrix_types
