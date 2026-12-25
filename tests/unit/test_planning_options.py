"""Verify native options are resolved before propagating tensor facts."""

import pytest
import torch

from tests.unit._helpers import _cpu_backend
from torch_tilelang import semantics


@pytest.mark.parametrize(
    "fn",
    [
        lambda x, d: x.softmax(0, dtype=d),
        lambda x, d: torch.nn.functional.softmax(x, dim=0, dtype=d),
        lambda x, d: torch.ops.aten.softmax.int(x, 0, d),
        lambda x, d: x.sum(0, dtype=d),
    ],
    ids=["method", "functional", "aten-positional", "sum"],
)
def test_autocast_distinguishes_omitted_and_explicit_dtype(fn):
    x = torch.ones(9, dtype=torch.float16)
    for dtype in (None, torch.bfloat16):
        gm = torch.fx.symbolic_trace(lambda x: fn(x, dtype))
        if next(n for n in gm.graph.nodes if n.op.startswith("call_")).target is torch.ops.aten.softmax.int:
            assert all(semantics.partition(gm, (x,)).values())
            continue
        out = semantics.trace(gm, (x,), matrix_matmul_only=True).outputs
        assert out.spec.torch_dtype == (dtype or x.dtype)


@pytest.mark.parametrize(
    "device,targets",
    [
        ("cpu", ("relu",)),
        ("meta", ("sum", "relu")),
    ],
)
def test_device_query_of_inferred_operand_controls_transfer_layout(monkeypatch, device, targets):
    def reduce(x, peer):
        return x[::2].to(device=peer.detach().device).sum(-1).relu()

    x, peer = torch.empty(6, 4), torch.empty(1, device=device)
    report = _cpu_backend(monkeypatch)(torch.fx.symbolic_trace(reduce), (x, peer)).graph_report
    (part,) = report.partitions
    assert part.targets == targets
