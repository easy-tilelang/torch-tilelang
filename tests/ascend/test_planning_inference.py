"""Exercise NPU planning facts across native operations and traced views."""

import pytest
import torch

import tilelang.testing
from tests.ascend.test_backend import _capture_backend
from torch_tilelang import GraphConfig, make_backend


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("source", ["cpu", "npu"])
@pytest.mark.parametrize("convert,op", [
    (lambda x, peer: x.to(peer, True), "to"),
    (lambda x, peer: x.type_as(peer), "type_as"),
], ids=["non-blocking", "type-as"])
def test_plain_fx_peer_cast_preserves_compiled_consumer(source, convert, op):
    def activate(x, peer):
        return convert(x, peer).relu()

    x = torch.linspace(-1, 1, 192, device=source).reshape(6, 32)
    peer = torch.ones(1, device="npu", dtype=torch.float16)
    run = make_backend(GraphConfig(compare_native=False))(torch.fx.symbolic_trace(activate), (x, peer))
    for value in (x, -x):
        torch.testing.assert_close(run(value, peer), activate(value, peer), check_stride=True)
    part, = run.graph_report.partitions
    assert part.targets == (("relu",) if source == "cpu" else (op, "relu"))
    assert part.compiled_calls == 2 and not part.fallback_calls


@tilelang.testing.requires_ascend
def test_registered_cast_source_stays_live_across_devices():
    class Transfer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("source", torch.linspace(-1, 1, 192).reshape(6, 32))

        def forward(self, peer):
            return self.source.to(peer, non_blocking=True).relu()

    gm = torch.fx.symbolic_trace(Transfer())
    peer = torch.ones(1, device="npu", dtype=torch.float16)
    run = make_backend()(gm, (peer,))
    for _ in range(2):
        torch.testing.assert_close(run(peer), gm(peer))
        gm.source.neg_()
    part, = run.graph_report.partitions
    assert part.targets == ("relu",) and not part.fallback_calls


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
