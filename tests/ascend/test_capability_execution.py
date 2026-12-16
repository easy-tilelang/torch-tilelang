"""Check native operator boundaries and neighboring Ascend launches on device."""

import pytest
import torch

import tilelang.testing
from tests.ascend._targets import runtime_targets
from tests.ascend.test_backend import _capture_backend
from torch_tilelang import GraphConfig, make_backend


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_biased_projection_and_promoting_concat(target, dtype):
    layer = torch.nn.Linear(4, 5, dtype=dtype, device="npu").eval()

    def project(x, y):
        return torch.cat((layer(x), y), dim=-1).relu()

    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target=target))
    compiled = torch.compile(project, backend=backend, fullgraph=True, dynamic=False)
    x = torch.randn(2, 3, 4, device="npu", dtype=dtype)
    y = torch.randn(2, 3, 2, device="npu", dtype=torch.float16)
    with torch.no_grad():
        for value in (x, -x):
            torch.testing.assert_close(compiled(value, y), project(value, y), check_stride=True)
    report, = reports
    assert [node.target.rsplit(".", 1)[-1] for node in report.native_nodes] == ["linear", "cat"]
    part, = report.partitions
    assert part.targets == ("relu",) and part.compiled_calls == 2 and not part.fallback_calls


@tilelang.testing.requires_ascend
@runtime_targets
def test_native_index_arithmetic_preserves_compiled_gather(target):
    def gather(x, i):
        return x[:, i + 1, i]

    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target=target))
    compiled = torch.compile(gather, backend=backend, fullgraph=True, dynamic=False)
    x = torch.arange(40, dtype=torch.float32, device="npu").view(2, 4, 5)
    i = torch.tensor([0, 2, 1], device="npu")
    for index in (i, i - 1):
        torch.testing.assert_close(compiled(x, index), gather(x, index))
    report, = reports
    native, = report.native_nodes
    assert native.target.endswith(".add")
    part, = report.partitions
    assert part.compiled_calls == 2 and part.kernel_count == 1 and not part.fallback_calls


@tilelang.testing.requires_ascend
@runtime_targets
def test_plain_fx_native_reductions_and_identity_cast(target):
    gm = torch.fx.symbolic_trace(lambda x, v: (x.sum(0), x.sum(), x.softmax(0), v.mean(-1), x.to(x.dtype)))
    x = torch.randn(4, 5, device="npu")
    v = torch.randn(7, device="npu")
    run = make_backend(GraphConfig(target=target))(gm, (x, v))
    result = run(x, v)
    torch.testing.assert_close(result, gm(x, v))
    assert result[-1] is x and not run.graph_report.partitions


@tilelang.testing.requires_ascend
@runtime_targets
def test_plain_fx_softmax_uses_tensor_dtype_in_compiled_partition(target):
    gm = torch.fx.symbolic_trace(lambda x, y: x.softmax(-1, dtype=y.dtype).relu())
    x = torch.linspace(-2, 2, 28, device="npu").reshape(4, 7)
    y = torch.ones(1, device="npu", dtype=torch.float16)
    run = make_backend(GraphConfig(target=target))(gm, (x, y))
    for value, other in ((x, y), (-x, y.float()), (x, y)):
        torch.testing.assert_close(run(value, other), gm(value, other), rtol=1e-3, atol=1e-5)
    part, = run.graph_report.partitions
    assert not run.graph_report.native_nodes and part.compiled_calls == 3 and not part.fallback_calls
