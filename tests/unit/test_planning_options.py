"""Verify native options are resolved before propagating tensor facts."""

import pytest
import torch

from tests.unit.test_runtime import _cpu_backend
from torch_tilelang.fx_ops import npu_autocast_policy


@pytest.mark.parametrize("fn", [
    lambda x, d: x.softmax(0, dtype=d),
    lambda x, d: torch.nn.functional.softmax(x, dim=0, dtype=d),
    lambda x, d: torch.ops.aten.softmax.int(x, 0, d),
    lambda x, d: x.sum(0, dtype=d),
], ids=["method", "functional", "aten-positional", "sum"])
def test_autocast_distinguishes_omitted_and_explicit_dtype(fn):
    gm = torch.fx.symbolic_trace(fn)
    _, dtype, op, _ = gm.graph.nodes
    assert npu_autocast_policy(op, {}, options={dtype: None}) == "fp32"
    assert npu_autocast_policy(op, {}, options={dtype: torch.bfloat16}) is None
    assert npu_autocast_policy(op, {}) is None


@pytest.mark.parametrize("device,targets", [
    ("cpu", ("relu",)),
    ("meta", ("sum", "relu")),
])
def test_device_query_of_inferred_operand_controls_transfer_layout(monkeypatch, device, targets):
    def reduce(x, peer):
        return x[::2].to(device=peer.detach().device).sum(-1).relu()

    x, peer = torch.empty(6, 4), torch.empty(1, device=device)
    report = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(reduce), (x, peer)).graph_report
    part, = report.partitions
    assert part.targets == targets
