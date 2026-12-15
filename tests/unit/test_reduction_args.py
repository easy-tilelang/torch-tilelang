"""Reduction aliases must preserve every intermediate shape across cache hits."""

import pytest
import torch
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from tests.unit.test_runtime import _cpu_backend
from torch_tilelang import GraphConfig, UnsupportedGraphError, fx_to_relax


@pytest.mark.parametrize("op", ["sum", "mean", "amax"])
@pytest.mark.parametrize("method", [False, True])
@pytest.mark.parametrize("kwargs", [
    {"axis": 1, "keepdim": True}, {"dim": -1, "keepdims": True}, {"axis": (-2,), "keepdims": True}, {"dim": []},
])
def test_reduction_argument_shapes(op, method, kwargs):
    def reduce(x):
        return getattr(x, op)(**kwargs) if method else getattr(torch, op)(input=x, **kwargs)

    x = torch.ones(2, 3, 5)
    info = fx_to_relax(torch.fx.symbolic_trace(reduce), (x,))["main"].ret_struct_info
    assert tuple(map(int, info.shape.values)) == reduce(x).shape


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
@pytest.mark.parametrize("fn", [
    lambda x: x - x.mean(axis=-1, keepdims=True),
    lambda x: x / x.sum(-1, keepdims=True),
    lambda x: x - torch.amax(x, dim=1, keepdims=True),
])
def test_broadcast_after_reduction_on_later_calls(monkeypatch, policy, fn):
    x = torch.ones(4, 4)
    gm = torch.fx.symbolic_trace(fn)
    FakeTensorProp(gm).propagate(x)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy=policy, strict=True))(gm, (x,))
    for value in (x, torch.arange(16.0).view_as(x)):
        torch.testing.assert_close(run(value), fn(value))
    (partition,) = run.graph_report.partitions
    assert not run.graph_report.native_nodes and partition.compiled_calls == 2


@pytest.mark.parametrize("fn", [
    lambda x: x.sum(1, axis=-1), lambda x: x.mean(dim=1, keepdim=True, keepdims=True),
    lambda x: torch.ops.aten.amax.default(x, axis=1), lambda x: torch.ops.aten.sum.default(x, dim=1),
])
def test_direct_import_rejects_invalid_reduction_bindings(fn):
    with pytest.raises(UnsupportedGraphError, match="argument"):
        fx_to_relax(torch.fx.symbolic_trace(fn), (torch.ones(2, 3),))


def test_intermediate_shape_checked_before_broadcast():
    gm = torch.fx.symbolic_trace(lambda x: x - x.mean(-1))
    reduced = next(node for node in gm.graph.nodes if node.target == "mean")
    reduced.meta["val"] = torch.empty((4, 1), device="meta")
    with pytest.raises(UnsupportedGraphError, match="mean.*shape"):
        fx_to_relax(gm, (torch.ones(4, 4),))


def test_changed_input_shape_does_not_reuse_stale_result_shapes():
    gm = torch.fx.symbolic_trace(lambda x: x.sum(-1, keepdim=True))
    FakeTensorProp(gm).propagate(torch.ones(2, 3))
    info = fx_to_relax(gm, (torch.ones(4, 5),))["main"].ret_struct_info
    assert tuple(map(int, info.shape.values)) == (4, 1)
