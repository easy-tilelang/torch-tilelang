"""Ordered partitions admit only eligible higher-rank penultimate sums."""

import pytest
import torch
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from tests.unit.test_runtime import _cpu_backend
from torch_tilelang import GraphConfig, fx_to_relax


def test_penultimate_sum_aliases(monkeypatch):
    def model(x):
        return torch.sum(input=x, axis=(-2,), keepdims=True), torch.ops.aten.sum.dim_IntList(x, [2])

    x = torch.arange(120.0).view(2, 3, 4, 5)
    gm = torch.fx.symbolic_trace(model)
    FakeTensorProp(gm).propagate(x)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy="ordered", strict=True))(gm, (x,))
    assert len(run.graph_report.partitions) == 1 and not run.graph_report.native_nodes
    outputs = fx_to_relax(gm, (x,))["main"].ret_struct_info.fields
    assert [tuple(map(int, out.shape.values)) for out in outputs] == [(2, 3, 1, 5), (2, 3, 5)]


@pytest.mark.parametrize("model", [
    lambda x: x.mean(-2),
    lambda x: x.amax(-2),
    lambda x: x.softmax(-2),
    lambda x: x.sum((1, 2)),
])
def test_penultimate_non_sum_reductions_stay_native(monkeypatch, model):
    x = torch.zeros(2, 3, 4, 5)
    gm = torch.fx.symbolic_trace(model)
    FakeTensorProp(gm).propagate(x)
    run = _cpu_backend(monkeypatch, config=GraphConfig(partition_policy="ordered"))(gm, (x,))
    node, = run.graph_report.native_nodes
    assert not run.graph_report.partitions and "axis" in node.reason
