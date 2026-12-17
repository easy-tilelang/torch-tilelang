"""Exercise NPU planning facts across native operations and traced views."""

import pytest
import torch

import tilelang.testing
from tests.ascend.test_backend import _capture_backend
from torch_tilelang import GraphConfig, make_backend


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("source,targets", [
    ("cpu", ("sum", "relu")),
    ("npu", ("relu",)),
])
def test_plain_fx_peer_device_distinguishes_copy_from_alias(source, targets):
    def reduce(x, peer):
        return x[::2].to(peer.device).sum(-1).relu()

    x = torch.arange(12 * 32, device=source, dtype=torch.float32).reshape(12, 32)
    peer = torch.ones(1, device="npu")
    run = make_backend()(torch.fx.symbolic_trace(reduce), (x, peer))
    for value in (x, -x):
        torch.testing.assert_close(run(value, peer), reduce(value, peer), check_stride=True)
    part, = run.graph_report.partitions
    assert part.targets == targets and not part.fallback_calls


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("transform,targets", [
    (lambda x: x.clone(), ("sum", "relu")),
    (lambda x: x.permute(1, 0), ("relu",)),
    (lambda x: x.detach().clone().permute(1, 0), ("relu",)),
], ids=["copy", "view", "chain"])
def test_dynamo_descendants_use_corrected_strides(transform, targets):
    def reduce(x):
        return transform(x.t().sin()).sum(-1).relu()

    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target="ascend"))
    run = torch.compile(reduce, backend=backend, fullgraph=True, dynamic=False)
    x = torch.linspace(0, 1, 192, dtype=torch.bfloat16, device="npu").reshape(32, 6)
    for value in (x, -x):
        torch.testing.assert_close(run(value), reduce(value), check_stride=True)
    report, = reports
    part, = report.partitions
    assert part.targets == targets and not part.fallback_calls


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("reduce", [
    lambda x, bias, dtype: x.softmax(0, dtype=dtype),
    lambda x, bias, dtype: x.sum(0, dtype=dtype),
    lambda x, bias, dtype: x.to(bias.device).softmax(0),
], ids=["optional-softmax", "optional-sum", "peer-device"])
def test_plain_fx_autocast_resolves_native_options(reduce):
    def activate(x, bias, dtype):
        return torch.nn.functional.gelu(reduce(x, bias, dtype)) + bias

    x = torch.linspace(0, 1, 192, dtype=torch.bfloat16, device="npu").reshape(6, 32)
    bias = torch.randn(32, device="npu")
    with torch.autocast("npu", dtype=torch.bfloat16):
        run = make_backend()(torch.fx.symbolic_trace(activate), (x, bias, None))
        for value in (x, -x):
            torch.testing.assert_close(run(value, bias, None), activate(value, bias, None), check_stride=True)
    part, = run.graph_report.partitions
    assert [target.rsplit(".", 1)[-1] for target in part.targets] == ["add"] and not part.fallback_calls
