"""Matrix precision must survive partitioning and changes to the autocast context."""

import pytest
import torch
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from tests.unit.test_runtime import _cpu_backend
from torch_tilelang import GraphConfig, UnsupportedGraphError, fx_to_relax


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
@pytest.mark.parametrize("op,shape", [
    pytest.param(lambda x, w: x @ w, (4, 4), id="matmul"),
    pytest.param(lambda x, w: x.mm(w), (4, 4), id="mm"),
    pytest.param(lambda x, w: torch.addmm(x, x, w), (4, 4), id="addmm"),
    pytest.param(lambda x, w: torch.nn.functional.linear(x, w), (4, 4), id="linear"),
    pytest.param(lambda x, w: torch.bmm(x, w.transpose(1, 2)), (2, 4, 4), id="bmm-nt"),
])
def test_implicit_matrix_cast_stays_native(monkeypatch, policy, op, shape):
    # A captured graph can be partitioned outside its original autocast context.
    args = (torch.ones(shape), torch.ones(shape))
    gm = torch.fx.symbolic_trace(op)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        FakeTensorProp(gm).propagate(*args)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy))(gm, args)
    assert not run.graph_report.partitions
    if policy == "ordered":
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
