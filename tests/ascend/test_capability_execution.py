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
def test_plain_fx_native_index_cast_keeps_gather(target):
    gm = torch.fx.symbolic_trace(lambda x, i, j: x[:, i.to(torch.int64) + 1, j])
    x = torch.arange(24, dtype=torch.float32, device="npu").view(2, 3, 4)
    i = torch.tensor([0, 1], device="npu", dtype=torch.int32)
    j = i.long()
    run = make_backend(GraphConfig(target=target))(gm, (x, i, j))
    for index in (i, i - 1):
        torch.testing.assert_close(run(x, index, j), gm(x, index, j))
    assert [n.target.rsplit(".", 1)[-1] for n in run.graph_report.native_nodes] == ["to", "add"]
    part, = run.graph_report.partitions
    assert len(part.targets) == 1 and part.targets[0].endswith(".paired_index")
    assert part.kernel_count == 1 and part.compiled_calls == 2 and not part.fallback_calls


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("fn,native,consumer", [
    (lambda x: x.to(torch.int64).float().relu(), ["to", "float"], "relu"),
    (lambda x: x.to(torch.float32, copy=True).sum(0).relu(), ["to", "sum"], "relu"),
    (lambda x: torch.nn.functional.gelu(x.to(torch.bfloat16, copy=True)), ["to"], "gelu"),
    (lambda x: x.to(x.device, dtype=torch.float32).sum(0).relu(), ["getattr", "to", "sum"], "relu"),
    (lambda x: torch.ops.aten._to_copy.default(x, dtype=torch.int64).float().relu(), ["_to_copy", "float"], "relu"),
    (lambda x: torch.add(input=x, other=x).sum(0).relu(), ["add", "sum"], "relu"),
], ids=["integer", "copy-reduction", "copy-gelu", "device-query", "aten-copy", "keyword"])
def test_plain_fx_native_signatures_keep_compiled_consumer(target, fn, native, consumer):
    gm = torch.fx.symbolic_trace(fn)
    x = torch.linspace(-3, 3, 24, device="npu").view(4, 6)
    run = make_backend(GraphConfig(target=target, compare_native=False))(gm, (x,))
    for value in (x, -x):
        torch.testing.assert_close(run(value), fn(value), check_stride=True)
    assert [n.target.removesuffix(".default").rsplit(".", 1)[-1] for n in run.graph_report.native_nodes] == native
    part, = run.graph_report.partitions
    assert [t.rsplit(".", 1)[-1] for t in part.targets] == [consumer]
    assert part.kernel_count == 1 and part.compiled_calls == 2 and not part.fallback_calls


@tilelang.testing.requires_ascend
@runtime_targets
def test_plain_fx_native_cast_input_rechecks_consumer(target):
    gm = torch.fx.symbolic_trace(lambda x, option: x.to(option, copy=True).sum(0).relu())
    x = torch.arange(-12, 12, device="npu", dtype=torch.float32).reshape(4, 6)
    run = make_backend(GraphConfig(target=target, compare_native=False))(gm, (x, x.device))
    for option in (x.device, torch.float16, torch.float32):
        torch.testing.assert_close(run(x, option), gm(x, option))
    assert [n.target for n in run.graph_report.native_nodes] == ["to", "sum"]
    part, = run.graph_report.partitions
    assert part.targets == ("relu",) and part.compiled_calls == 3 and not part.fallback_calls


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
    run = make_backend(GraphConfig(target=target, compare_native=False))(gm, (x, y))
    for value, other in ((x, y), (-x, y.float()), (x, y)):
        torch.testing.assert_close(run(value, other), gm(value, other), rtol=1e-3, atol=1e-5)
    part, = run.graph_report.partitions
    assert not run.graph_report.native_nodes and part.compiled_calls == 3 and not part.fallback_calls


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("dynamo", [False, True], ids=["plain-fx", "dynamo"])
def test_keyword_cast_preserves_rounding_after_native_boundary(target, dynamo):
    def residual(x, y):
        value = x.clone()
        return (x - value.to(tensor=y).float()).relu(), value.type_as(other=y).relu()

    torch._dynamo.reset()
    x = torch.ones(3, 4, device="npu")
    y = x.half()
    backend, reports = _capture_backend(GraphConfig(target=target))
    run = torch.compile(residual, backend=backend, fullgraph=True, dynamic=False) if dynamo else backend(
        torch.fx.symbolic_trace(residual), (x, y)
    )
    # The initial value is exactly representable. Only the cache hit exposes a missing cast.
    for value in (x, torch.full_like(x, 2049)):
        torch.testing.assert_close(run(value, y), residual(value, y), rtol=0, atol=0)
    report, = reports
    part, = report.partitions
    assert [n.target for n in report.native_nodes] == ["clone"]
    assert part.kernel_count > 0 and part.compiled_calls == 2 and not part.fallback_calls


@tilelang.testing.requires_ascend
@runtime_targets
def test_dynamo_keyword_matrix_and_softmax_operands(target):
    def normalize(a, b):
        return torch.softmax(x=torch.matmul(x2=b, x1=a), axis=-1)

    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target=target))
    run = torch.compile(normalize, backend=backend, fullgraph=True, dynamic=False)
    x = torch.arange(12, device="npu", dtype=torch.float32).reshape(3, 4)
    w = torch.arange(20, device="npu", dtype=torch.float32).reshape(4, 5) / 64
    for value in (x, -x):
        torch.testing.assert_close(run(value, w), normalize(value, w), rtol=1e-4, atol=1e-5)
    report, = reports
    part, = report.partitions
    assert not report.native_nodes and part.compiled_calls == 2 and not part.fallback_calls


@tilelang.testing.requires_ascend
@runtime_targets
def test_plain_fx_positional_device_preserves_copy(target):
    gm = torch.fx.symbolic_trace(lambda x: x.relu().to("cpu", dtype=torch.float16))
    x = torch.randn(3, 4, device="npu")
    run = make_backend(GraphConfig(target=target, compare_native=False))(gm, (x,))
    torch.testing.assert_close(run(x), gm(x))
    native, = run.graph_report.native_nodes
    part, = run.graph_report.partitions
    assert native.target == "to" and part.targets == ("relu",) and part.compiled_calls == 1


@tilelang.testing.requires_ascend
@runtime_targets
def test_plain_fx_zero_kernel_plan_preserves_view_and_index_guards(target):
    gm = torch.fx.symbolic_trace(lambda x, t, i, j: x.reshape(-1).to(t[:, i, j].dtype))
    x, t = torch.randn(3, 4, device="npu"), torch.randn(2, 3, 4, device="npu")
    i, j = torch.tensor([0, 1], device="npu"), torch.tensor([1, 2], device="npu")
    run = make_backend(GraphConfig(target=target))(gm, (x, t, i, j))
    view = run(x, t, i, j)
    torch.testing.assert_close(view, gm(x, t, i, j), check_stride=True)
    assert view.data_ptr() == x.data_ptr()
    part, = run.graph_report.partitions
    assert part.compiled and part.kernel_count == 0 and not part.kernels and not part.fallback_calls
    assert part.backend_decision is None
    i.fill_(3)
    with pytest.raises(IndexError, match="dimension 1"):
        run(x, t, i, j)
    i.fill_(-1)
    assert run(x, t, i, j).data_ptr() == x.data_ptr()


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("select,compiled", [
    (lambda x: x[::2], ["add"]),
    (lambda x: x[:, 1:], ["add"]),
    (lambda x: x[::2].detach().to(torch.bfloat16), ["add"]),
    (lambda x: x[::2].to(device=x.device), ["add"]),
    (lambda x: x.t().clone(), ["add"]),
    (lambda x: x[1:], ["gelu", "add"]),
    (lambda x: x[::2].contiguous(), ["gelu", "add"]),
], ids=["step", "columns", "alias", "same-device", "transpose", "row-offset", "materialized"])
def test_plain_fx_view_layout_is_checked_by_each_consumer(target, select, compiled):
    def activate(x, bias):
        return torch.nn.functional.gelu(select(x)) + bias

    x = torch.randn(12, 32, dtype=torch.bfloat16, device="npu")
    bias = torch.randn(select(x).shape[-1], dtype=x.dtype, device=x.device)
    run = make_backend(GraphConfig(target=target, compare_native=False))(torch.fx.symbolic_trace(activate), (x, bias))
    for value in (x, -x):
        torch.testing.assert_close(run(value, bias), activate(value, bias), check_stride=True)
    part, = run.graph_report.partitions
    assert [t.rsplit(".", 1)[-1] for t in part.targets] == compiled
    assert part.compiled_calls == 2 and not part.fallback_calls


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("convert", [
    lambda x: x.double(),
    lambda x: x.to(torch.float64),
    lambda x: torch.ops.aten._to_copy.default(x, dtype=torch.float64),
    lambda x: torch.ops.aten.to.dtype(x, torch.float64),
], ids=["double", "to", "aten-copy", "aten-to"])
@pytest.mark.parametrize("dynamo", [False, True], ids=["plain-fx", "dynamo"])
def test_native_conversion_consumer_uses_actual_npu_dtype(target, convert, dynamo):
    def activate(x):
        return convert(x).relu()

    x = torch.randn(12, 32, dtype=torch.bfloat16, device="npu")
    if convert(x).dtype != torch.float32:
        pytest.skip("This NPU retains FP64 for dtype-only casts")
    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target=target))
    run = torch.compile(activate, backend=backend, fullgraph=True, dynamic=False) if dynamo else backend(
        torch.fx.symbolic_trace(activate), (x,)
    )
    for value in (x, -x):
        torch.testing.assert_close(run(value), activate(value), rtol=0, atol=0, check_stride=True)
    report, = reports
    part, = report.partitions
    assert part.targets == ("relu",) and part.compiled_calls == 2 and not part.fallback_calls


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("dim,dtype,compiled", [
    (0, None, ["add"]),
    (-1, None, ["add"]),
    (0, torch.bfloat16, ["gelu", "add"]),
], ids=["native-axis", "supported-axis", "explicit-dtype"])
def test_plain_fx_autocast_respects_softmax_precision(target, dim, dtype, compiled):
    def activate(x, bias):
        return torch.nn.functional.gelu(x.softmax(dim, dtype=dtype)) + bias

    x = torch.randn(6, 32, dtype=torch.bfloat16, device="npu")
    bias = torch.randn(32, device=x.device, dtype=dtype or torch.float32)
    with torch.autocast("npu", dtype=torch.bfloat16):
        run = make_backend(GraphConfig(target=target, compare_native=False))(torch.fx.symbolic_trace(activate), (x, bias))
        for value in (x, -x):
            torch.testing.assert_close(run(value, bias), activate(value, bias), check_stride=True)
    part, = run.graph_report.partitions
    assert [t.rsplit(".", 1)[-1] for t in part.targets] == compiled
    assert part.compiled_calls == 2 and not part.fallback_calls


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("shape", [(6, 16), (2, 3, 16)])
def test_plain_fx_autocast_matrix_result_keeps_compiled_activation(target, shape):
    def project(x, w, b):
        return torch.nn.functional.gelu(torch.nn.functional.linear(x, w, b))

    x, w, b = (torch.randn(size, device="npu") for size in (shape, (32, 16), (32,)))
    with torch.autocast("npu", dtype=torch.bfloat16):
        run = make_backend(GraphConfig(target=target, compare_native=False))(torch.fx.symbolic_trace(project), (x, w, b))
        for value in (x, -x):
            torch.testing.assert_close(run(value, w, b), project(value, w, b), check_stride=True)
    part, = run.graph_report.partitions
    assert [t.rsplit(".", 1)[-1] for t in part.targets] == ["gelu"]
    assert part.compiled_calls == 2 and not part.fallback_calls


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("fn,native", [
    (lambda x: x.double().sum(0).relu(), ["double", "sum"]),
    (lambda x: x.to(device=x.device, dtype=torch.float64).float().relu(), ["getattr", "to", "float"]),
], ids=["converted-rank", "explicit-device"])
def test_plain_fx_conversion_preserves_other_known_constraints(fn, native):
    x = torch.randn(12, 32, device="npu")
    if x.double().dtype != torch.float32 or x.to(device=x.device, dtype=torch.float64).dtype != torch.float64:
        pytest.skip("Requires distinct NPU dtype-only and explicit-device FP64 behavior")
    run = make_backend(GraphConfig(compare_native=False))(torch.fx.symbolic_trace(fn), (x,))
    for value in (x, -x):
        torch.testing.assert_close(run(value), fn(value), rtol=0, atol=0, check_stride=True)
    assert [n.target.rsplit(".", 1)[-1] for n in run.graph_report.native_nodes] == native
    part, = run.graph_report.partitions
    assert part.targets == ("relu",) and part.compiled_calls == 2 and not part.fallback_calls


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("enabled", [False, True])
def test_dynamo_uses_autocast_context_of_each_operation(enabled):
    def reduce(x):
        with torch.autocast("npu", dtype=torch.bfloat16, enabled=enabled):
            return x.sum(-1).relu()

    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target="ascend"))
    x = torch.linspace(0, 1, 192, device="npu", dtype=torch.bfloat16).reshape(6, 32)
    with torch.autocast("npu", dtype=torch.bfloat16, enabled=not enabled):
        run = torch.compile(reduce, backend=backend, fullgraph=True, dynamic=False)
        for value in (x, -x):
            torch.testing.assert_close(run(value), reduce(value), check_stride=True)
    report, = reports
    part, = report.partitions
    assert part.targets == (("relu",) if enabled else ("sum", "relu"))
    assert part.compiled_calls == 2 and not part.fallback_calls


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("dynamo", [False, True], ids=["plain-fx", "dynamo"])
@pytest.mark.parametrize("op,compiled", [
    (torch.sin, ("sum", "relu")),
    (torch.nn.functional.gelu, ("relu",)),
], ids=["dense-result", "preserve-transpose"])
def test_native_output_layout_controls_reduction(op, compiled, dynamo):
    def reduce(x):
        return op(x.t()).sum(-1).relu()

    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target="ascend"))
    x = torch.linspace(0, 1, 192, device="npu", dtype=torch.bfloat16).reshape(32, 6)
    run = torch.compile(reduce, backend=backend, fullgraph=True, dynamic=False) if dynamo else backend(
        torch.fx.symbolic_trace(reduce), (x,)
    )
    for value in (x, -x):
        torch.testing.assert_close(run(value), reduce(value), check_stride=True)
    report, = reports
    part, = report.partitions
    assert part.targets == compiled and part.compiled_calls == 2 and not part.fallback_calls
