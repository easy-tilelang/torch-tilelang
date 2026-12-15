"""Exercise real Dynamo capture, Ascend kernels, and Torch-owned output lifetime."""

import pytest
import torch

import tilelang.testing
from torch_tilelang import GraphConfig, UnsupportedGraphError, make_backend
from torch_tilelang.frontend import fx_to_relax
from torch_tilelang.fusion import kernel_count, make_fusion_candidate, validate_runner
from torch_tilelang.runtime import build_runner


_BACKENDS = [pytest.param("ascend", "tvm_ffi", id="ascendc"), pytest.param("pto", "pto", id="pto", marks=pytest.mark.pto)]


def _config(target, execution_backend, **options):
    return GraphConfig(target=target, execution_backend=execution_backend, strict=True, **options)


def _capture_kernels(monkeypatch):
    import torch_tilelang.runtime as runtime

    compile_kernel = runtime._compile_kernel
    kernels = []

    def capture(func, config):
        kernel = compile_kernel(func, config)
        kernels.append(kernel)
        return kernel

    monkeypatch.setattr(runtime, "_compile_kernel", capture)
    return kernels


def _assert_kernel_backends(kernels, execution_backend):
    kernels = tuple(kernels)
    assert kernels
    if execution_backend == "pto":
        from tilelang.jit.adapter.pto import PTOKernelAdapter

        expected_adapter = PTOKernelAdapter
    else:
        from tilelang.jit.adapter.tvm_ffi import TVMFFIKernelAdapter

        expected_adapter = TVMFFIKernelAdapter
    for kernel in kernels:
        assert kernel.execution_backend == execution_backend
        assert isinstance(kernel.adapter, expected_adapter)


def _assert_graph_kernels(reports, kernels, execution_backend, expected_rules):
    (report,) = reports
    assert report.partitions and not report.native_nodes
    assert all(part.compiled and part.compiled_calls == 2 and part.fallback_calls == 0 for part in report.partitions)
    rules = {str(kernel.prim_func.attrs.get("tl.graph_schedule")) for kernel in kernels}
    assert expected_rules <= rules
    _assert_kernel_backends(kernels, execution_backend)


def _model(x, bias):
    return torch.relu(x + bias) * bias


def _capture_backend(config):
    reports = []
    backend = make_backend(config)

    def capture(gm, inputs):
        runner = backend(gm, inputs)
        reports.append(runner.graph_report)
        return runner

    return capture, reports


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_torch_compile_uses_ascend_kernels(dtype, target, execution_backend, monkeypatch):
    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend))
    compiled = torch.compile(_model, backend=backend, fullgraph=True)
    x = torch.randn(7, 65, device="npu", dtype=dtype)
    bias = torch.randn(65, device="npu", dtype=dtype)

    actual = compiled(x, bias)
    torch.testing.assert_close(actual, _model(x, bias))
    assert reports and reports[-1].partitions
    assert all(partition.compiled and partition.compiled_calls == 1 for partition in reports[-1].partitions)
    assert sum(partition.kernel_count for partition in reports[-1].partitions) == 3
    assert all(partition.fallback_calls == 0 for partition in reports[-1].partitions)
    assert all(partition.execution_backend == execution_backend for partition in reports[-1].partitions)
    _assert_kernel_backends(kernels, execution_backend)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("policy", ["ordered", "conservative"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_torch_compile_overlapping_readonly_slices(policy, dtype, target, execution_backend, monkeypatch):
    from tilelang.jit.kernel import JITKernel

    torch._dynamo.reset()
    backend, reports = _capture_backend(_config(target, execution_backend, partition_policy=policy))
    compiled = torch.compile(torch.add, backend=backend, fullgraph=True, dynamic=False)
    launches = []
    call = JITKernel.__call__

    def layout(tensor):
        return (tensor.data_ptr(), tensor.storage_offset(), tensor.shape, tensor.stride())

    def capture(kernel, lhs, rhs, output):
        launches.append((kernel, (layout(lhs), layout(rhs)), output.data_ptr()))
        return call(kernel, lhs, rhs, output)

    monkeypatch.setattr(JITKernel, "__call__", capture)
    base = torch.arange(80, device="npu", dtype=dtype)
    original = base.cpu()
    saved = []
    for left, right, width in ((4, 8, 4), (1, 8, 1), (4, 3, 1), (4, 8, 4)):
        lhs = base[left:left + 64].view(2, 32)
        rhs = base[right:right + 64].view(2, 32)
        launches.clear()
        actual = compiled(lhs, rhs)
        expected = (original[left:left + 64] + original[right:right + 64]).view(2, 32)
        torch.testing.assert_close(actual.cpu(), expected)
        # A new partition signature also launches the kernel for validation.
        _assert_kernel_backends((kernel for kernel, _, _ in launches), execution_backend)
        for kernel, inputs, _ in launches:
            assert sorted(inputs) == sorted((layout(lhs), layout(rhs)))
            assert int(kernel.prim_func.attrs["tl.graph_vector_width"]) == width
        output_ptr = launches[-1][-1]
        assert actual.data_ptr() == output_ptr and actual.storage_offset() == 0
        assert actual.untyped_storage().data_ptr() != base.untyped_storage().data_ptr()
        saved.append((actual, expected))

    assert len({out.data_ptr() for out, _ in saved}) == len(saved)
    for out, expected in saved:
        torch.testing.assert_close(out.cpu(), expected)
    torch.testing.assert_close(base.cpu(), original)
    assert all(report.partitions and not report.native_nodes for report in reports)
    partitions = [part for report in reports for part in report.partitions]
    assert all(part.compiled and part.kernel_count == 1 and part.fallback_calls == 0 for part in partitions)
    assert sum(part.compiled_calls for part in partitions) == len(saved)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("policy", ["ordered", "conservative"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_torch_compile_readonly_matrix_transpose(dtype, policy, target, execution_backend, monkeypatch):
    from tilelang.jit.kernel import JITKernel

    def model(a, b):
        summed = a + b
        return torch.relu(a), summed, torch.relu(summed)

    torch._dynamo.reset()
    backend, reports = _capture_backend(_config(target, execution_backend, partition_policy=policy))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    native_call = JITKernel.__call__
    launches = []

    def capture(kernel, *args):
        layouts = [(x.data_ptr(), x.shape, x.stride()) for x in args]
        launches.append((kernel, layouts[:-1], layouts[-1][0]))
        return native_call(kernel, *args)

    monkeypatch.setattr(JITKernel, "__call__", capture)
    storage = torch.arange(-23, 37, device="npu", dtype=dtype)
    view = storage.view(12, 5).t()
    dense = view.contiguous() + 2
    other = (storage * -2).view(12, 5).t()
    bias = torch.arange(12, device="npu", dtype=dtype)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    saved = []
    for lhs, rhs in ((view, dense), (dense, other), (view, other), (view, bias)):
        launches.clear()
        with torch.npu.stream(stream):
            actual = compiled(lhs, rhs)
            expected = model(lhs, rhs)
        torch.npu.current_stream().wait_stream(stream)
        torch.testing.assert_close(actual, expected, check_stride=True)
        _assert_kernel_backends((kernel for kernel, _, _ in launches), execution_backend)
        inputs = {layout for _, reads, _ in launches for layout in reads}
        for operand in (lhs, rhs):
            physical = operand if operand.is_contiguous() else operand.t()
            assert (operand.data_ptr(), physical.shape, physical.stride()) in inputs
        outputs = {ptr for _, _, ptr in launches}
        for result in actual:
            assert result.data_ptr() in outputs
            assert result.storage_offset() == 0
            assert result.data_ptr() not in (lhs.data_ptr(), rhs.data_ptr())
        saved.extend(zip(actual, expected))

    assert len({out.data_ptr() for out, _ in saved}) == len(saved)
    for result, eager in saved:
        torch.testing.assert_close(result, eager, check_stride=True)
    torch.testing.assert_close(storage, torch.arange(-23, 37, device="npu", dtype=dtype))
    assert reports and all(r.partitions and not r.native_nodes for r in reports)
    assert all(p.compiled and p.fallback_calls == 0 for r in reports for p in r.partitions)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("policy", ["ordered", "conservative"])
def test_partition_returns_shared_transpose_and_fresh_relu(policy, target, execution_backend, monkeypatch):
    import importlib

    def model(x):
        view = x.t()
        return view, (torch.relu(view), view)

    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend_module = importlib.import_module("torch_tilelang.backend")
    convert = backend_module.fx_to_relax
    partition_targets = []

    def inspect_partition(gm, *args, **kwargs):
        partition_targets.append([node.target for node in gm.graph.nodes if node.op in ("call_method", "call_function")])
        return convert(gm, *args, **kwargs)

    monkeypatch.setattr(backend_module, "fx_to_relax", inspect_partition)
    backend, reports = _capture_backend(_config(target, execution_backend, partition_policy=policy))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    stream = torch.npu.Stream()
    saved = []
    with torch.npu.stream(stream):
        for shift in (0, 7):
            x = torch.arange(-21 + shift, 21 + shift, device="npu", dtype=torch.float32).view(6, 7)
            expected = torch.relu(x.t())
            view, (result, duplicate) = compiled(x)
            assert duplicate is view
            assert view.data_ptr() == x.data_ptr() and result.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
            assert view.storage_offset() == x.storage_offset() == 0
            torch.testing.assert_close(view, x.t(), check_stride=True)
            x[0, 1] = 91
            assert view[1, 0].item() == 91
            view[2, 3] = -82
            assert x[3, 2].item() == -82
            saved.append((view, x.t().clone(), result, expected))
    torch.npu.current_stream().wait_stream(stream)
    assert saved[0][0].data_ptr() != saved[1][0].data_ptr() and saved[0][2].data_ptr() != saved[1][2].data_ptr()
    for view, snapshot, result, expected in saved:
        torch.testing.assert_close(view, snapshot)
        torch.testing.assert_close(result, expected, check_stride=True)
    # A native t() followed by a separately compiled ReLU would also pass the
    # pointer checks. Both operators must reach the same partition importer.
    assert len(partition_targets) == 1 and "t" in partition_targets[0] and torch.relu in partition_targets[0]
    assert len(kernels) == 1
    _assert_kernel_backends(kernels, execution_backend)
    (report,) = reports
    assert not report.native_nodes
    (partition,) = report.partitions
    assert partition.compiled and partition.kernel_count == 1 and partition.compiled_calls == 2 and partition.fallback_calls == 0


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
def test_cpu_import_uses_npu_result_strides_and_preserves_views(target, execution_backend):
    def model(x):
        owner = torch.relu(x)
        view = owner.t()
        return owner, (view, view.t(), x)

    base = torch.arange(-17, 18, dtype=torch.float32).view(5, 7)
    mod = fx_to_relax(torch.fx.symbolic_trace(model), (base.t(),))
    x = base.npu().t()
    for candidate in (mod, make_fusion_candidate(mod)):
        runner = build_runner(candidate, _config(target, execution_backend))
        owner, (view, back, original) = actual = runner(x)
        torch.testing.assert_close(actual, model(x), check_stride=True)
        assert original is x and owner.is_contiguous()
        assert owner.data_ptr() == view.data_ptr() == back.data_ptr() != x.data_ptr()


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
def test_cpu_import_checks_transpose_consumers_for_the_target_device(target, execution_backend):
    from torch_tilelang.frontend import UnsupportedGraphError

    base = torch.arange(35.0).view(5, 7)
    x = base.npu().t()
    # Only NPU eager gives ReLU a dense result suitable for this reduction.
    reduction = torch.fx.symbolic_trace(lambda a: torch.relu(a).sum(-1))
    mod = fx_to_relax(reduction, (base.t(),))
    with pytest.raises(UnsupportedGraphError, match="transpose inputs require"):
        build_runner(mod, kernel_compiler=lambda *_: pytest.fail("unexpected compilation"))
    runner = build_runner(mod, _config(target, execution_backend))
    torch.testing.assert_close(runner(x), reduction(x))

    # Transposing ReLU's result reverses which executor admits the reduction.
    reduction = torch.fx.symbolic_trace(lambda a: torch.relu(a).t().sum(-1))
    mod = fx_to_relax(reduction, (base.t(),))
    with pytest.raises(UnsupportedGraphError, match="transpose inputs require"):
        build_runner(mod, _config(target, execution_backend))


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
def test_injected_runner_checks_only_device_specific_output_layouts(target, execution_backend):
    from torch_tilelang.frontend import UnsupportedGraphError
    from torch_tilelang.layout import TRANSPOSE_OUTPUTS_ATTR
    from torch_tilelang.runtime import _compile_kernel

    config = _config(target, execution_backend)
    base = torch.arange(-17, 18, dtype=torch.float32).view(5, 7)
    gm = torch.fx.symbolic_trace(lambda a: torch.relu(a))
    mod = fx_to_relax(gm, (base.t(),))
    x = base.npu()
    with pytest.raises(UnsupportedGraphError, match="CPU-specific output layouts"):
        build_runner(mod, config, kernel_compiler=_compile_kernel)(x.t())

    portable = torch.fx.symbolic_trace(lambda a: torch.relu(a).t())
    mod = fx_to_relax(portable, (base,))
    actual = build_runner(mod, config, kernel_compiler=_compile_kernel)(x)
    torch.testing.assert_close(actual, portable(x), check_stride=True)

    # A manually supplied raw Relax layout remains authoritative on Ascend.
    mod = fx_to_relax(gm, (base,))
    mod["main"] = mod["main"].with_attr(TRANSPOSE_OUTPUTS_ATTR, [0])
    actual = build_runner(mod, config)(x)
    assert actual.stride() == (1, x.shape[0])
    torch.testing.assert_close(actual, gm(x))


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
def test_fusion_preserves_transpose_alias_at_graph_output(target, execution_backend):
    def model(x, bias):
        view = x.t()
        return view, torch.relu(view + bias)

    x = torch.arange(-21.0, 21.0, device="npu").view(6, 7)
    bias = torch.arange(6.0, device="npu")
    gm = torch.fx.symbolic_trace(model)
    original = fx_to_relax(gm, (x, bias))
    candidate = make_fusion_candidate(original)
    assert kernel_count(original) == 2 and kernel_count(candidate) == 1
    runner = build_runner(candidate, _config(target, execution_backend))
    _assert_kernel_backends(runner.kernels.values(), execution_backend)
    validate_runner(runner, model, (x, bias))
    view, result = runner(x, bias)
    torch.testing.assert_close((view, result), model(x, bias), check_stride=True)
    assert view.data_ptr() == x.data_ptr() and result.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
    view[4, 1] = 99
    assert x[1, 4].item() == 99


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("view_in_graph", [False, True], ids=["external_view", "returned_view"])
def test_transpose_runner_rejects_fractal_storage_before_launch(view_in_graph, target, execution_backend, monkeypatch):
    import torch_npu
    from tilelang.jit.kernel import JITKernel
    from torch_tilelang.backend import _signature

    base = torch.arange(17 * 19, device="npu", dtype=torch.float16).view(17, 19)
    x = base if view_in_graph else base.t()
    peer = base.t().contiguous()
    packed = torch_npu.npu_format_cast(base, 29)
    if not view_in_graph:
        packed = packed.t()
    packed_peer = torch_npu.npu_format_cast(peer, 29)
    if torch_npu.get_npu_format(packed) == torch_npu.get_npu_format(x):
        pytest.skip("This device did not materialize FRACTAL_NZ storage")

    def model(a, b):
        if view_in_graph:
            view = a.t()
            return view, view + b
        return a + b

    gm = torch.fx.symbolic_trace(model)
    runner = build_runner(fx_to_relax(gm, (x, peer)), _config(target, execution_backend))
    launch = JITKernel.__call__
    calls = []

    def capture(kernel, *args):
        calls.append(kernel)
        assert all(torch_npu.get_npu_format(arg) != torch_npu.get_npu_format(packed) for arg in args)
        return launch(kernel, *args)

    monkeypatch.setattr(JITKernel, "__call__", capture)
    expected = model(x, peer)
    torch.testing.assert_close(runner(x, peer), expected, check_stride=True)
    for operands in ((packed, peer), (x, packed_peer)):
        for plain, other in zip((x, peer), operands):
            assert (plain.shape, plain.stride(), plain.storage_offset()) == (other.shape, other.stride(), other.storage_offset())
        assert _signature(operands, transpose_views=view_in_graph) != _signature((x, peer), transpose_views=view_in_graph)
        with pytest.raises(ValueError, match="layout"):
            runner(*operands)
        assert len(calls) == 1
    torch.testing.assert_close(runner(x, peer), expected, check_stride=True)
    assert len(calls) == 2


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_torch_compile_silu(dtype, target, execution_backend, monkeypatch):
    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend))
    compiled = torch.compile(torch.nn.functional.silu, backend=backend, fullgraph=True)

    x = torch.linspace(-8, 8, 65).to(dtype)
    x[:10] = torch.tensor([float("-inf"), -100, -88, -20, -0.0, 0.0, 20, 100, float("inf"), float("nan")], dtype=dtype)
    x = x.to("npu")
    rtol = {torch.float16: 1e-3, torch.bfloat16: 1.6e-2, torch.float32: 1.3e-6}[dtype]
    for value in (torch.zeros_like(x), x):
        actual = compiled(value).cpu()
        expected = torch.nn.functional.silu(value).cpu()
        # Negative-tail results can be many orders smaller than the default atol.
        torch.testing.assert_close(actual, expected, equal_nan=True, rtol=rtol, atol=0)
        zeros = expected == 0
        assert torch.equal(actual[zeros].signbit(), expected[zeros].signbit())

    (report,) = reports
    (partition,) = report.partitions
    assert partition.compiled and partition.kernel_count == 1
    assert partition.compiled_calls == 2 and partition.fallback_calls == 0
    _assert_kernel_backends(kernels, execution_backend)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "width,eps,affine,policy",
    [
        (65, None, True, "ordered"),
        (128, 1e-5, False, "conservative"),
        (16384, 0.0, True, "ordered"),
        (16385, None, True, "conservative"),
        (32768, 1e-5, False, "ordered"),
        (32769, 0.0, False, "conservative"),
    ],
)
def test_torch_compile_native_rmsnorm(width, eps, affine, policy, dtype, target, execution_backend, monkeypatch):
    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend, partition_policy=policy))
    weight_dtype = torch.float32 if eps is None else dtype
    model = torch.nn.RMSNorm(width, eps=eps, elementwise_affine=affine, device="npu", dtype=weight_dtype).eval()
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    x = torch.linspace(-2, 2, width, dtype=torch.float32).to(dtype).repeat(7, 1)
    x[0].zero_()
    x[1].fill_(2 ** -12)
    # For BF16/FP32 the sum of squares overflows before the division by width.
    x[3].fill_(1e4 if dtype == torch.float16 else 1e19)
    x[4].zero_()
    x[4, -1] = 1
    x[5, -1], x[6, -1] = float("nan"), float("inf")
    x = x.to("npu")

    with torch.no_grad():
        warmup = torch.ones_like(x)
        torch.testing.assert_close(compiled(warmup), model(warmup))
        if affine:
            model.weight.fill_(1.375)
            model.weight[-1] = 0.5
        actual = compiled(x).cpu()
        expected = model(x).cpu()
    torch.testing.assert_close(actual, expected, equal_nan=True)
    if eps == 0 and not affine:
        # With one nonzero sample, its normalized value is sqrt(width).
        torch.testing.assert_close(actual[4, -1], actual.new_tensor(width**0.5))
    if width == 65 and dtype != torch.float32:
        # At this magnitude 1.375 distinguishes FP32 weighting from rounding
        # the normalized activation before the multiplication in both dtypes.
        torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)

    _assert_graph_kernels(reports, kernels, execution_backend, {"last_axis_mean"})
    (part,) = reports[0].partitions
    if policy == "ordered":
        assert len(part.targets) == 1 and "rms_norm" in part.targets[0]


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize(
    "width,dtype,keepdim,policy",
    [
        (16383, torch.float16, False, "ordered"),
        (16384, torch.bfloat16, True, "conservative"),
        (16385, torch.float32, True, "ordered"),
        (32768, torch.float16, False, "conservative"),
        (32769, torch.bfloat16, True, "ordered"),
        (65537, torch.float32, False, "conservative"),
    ],
)
def test_torch_compile_last_axis_reductions(width, dtype, keepdim, policy, target, execution_backend, monkeypatch):
    def model(x):
        return x.sum(-1, keepdim=keepdim), x.mean(-1, keepdim=keepdim), x.amax(-1, keepdim=keepdim)

    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend, partition_policy=policy))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)

    # A negative maximum in the last lane detects zero padding; the sparse
    # row gives the final element a visible contribution even in low precision.
    x = torch.zeros((9, width), dtype=dtype)
    x[0].fill_(-8)
    x[0, -1] = -3
    x[1, -1] = float("nan")
    x[2].fill_(float("-inf"))
    x[3, -1] = float("inf")
    x[4].fill_(-0.0)
    x[5, 0], x[5, -1] = float("nan"), 42
    x[6, ::4096], x[6, -1] = 8, 256
    x[7, 0], x[7, -1] = float("inf"), float("-inf")
    x[8].fill_(100 if dtype == torch.float16 else 1e35)
    x = x.to("npu")
    warmup = torch.ones_like(x)
    warmup[0].fill_(-0.0)
    warmup[1].zero_()
    warmup[0, -1], warmup[1, -1] = 0.0, -0.0
    warmup[2].zero_()
    warmup[2, 0], warmup[2, -1] = 3, -3
    for values in (warmup, x):
        actual = compiled(values)
        expected = model(values)
        for op, got, want in zip(("sum", "mean", "amax"), actual, expected, strict=True):
            got, want = got.cpu(), want.cpu()
            torch.testing.assert_close(got, want, equal_nan=True, atol=0, rtol=torch.finfo(dtype).eps * 2)
            zero = want == 0
            if values is x and op != "amax":
                # On an all-negative-zero row CANN may retain -0 for sum
                # and mean; the existing FP32 accumulator starts at +0.
                assert got[4].item() == 0
                zero[4] = False
            assert torch.equal(got[zero].signbit(), want[zero].signbit())

    _assert_graph_kernels(reports, kernels, execution_backend, {"last_axis_sum", "last_axis_mean", "last_axis_max"})


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize(
    "rows,columns,dim,keepdim,dtype,policy",
    [
        (33, 33, 1, False, torch.float16, "ordered"),
        (4, 257, 1, False, torch.float32, "ordered"),
        (8, 32, -2, True, torch.bfloat16, "conservative"),
        (7, 7, -2, True, torch.bfloat16, "conservative"),
        (7, 7, 1, False, torch.float32, "ordered"),
        (16385, 7, -2, True, torch.float32, "ordered"),
        (16385, 7, 1, False, torch.float16, "conservative"),
        (32769, 9, 1, False, torch.bfloat16, "ordered"),
        (1, 7, -2, True, torch.float32, "conservative"),
    ],
)
def test_torch_compile_middle_axis_reductions(rows, columns, dim, keepdim, dtype, policy, target, execution_backend, monkeypatch):
    def model(x):
        return x.sum(dim, keepdim=keepdim), x.mean(dim, keepdim=keepdim), x.amax(dim, keepdim=keepdim)

    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend, partition_policy=policy))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)

    # The only contribution is in the last row of batch 1, at column 3.
    sparse = torch.zeros((2, rows, columns), dtype=dtype, device="npu")
    sparse[1, -1, 3] = 7
    first_outputs = compiled(sparse)
    for result, value in zip(first_outputs, (7, 7 / rows, 7), strict=True):
        expected = torch.zeros((2, columns), dtype=dtype)
        expected[1, 3] = value
        torch.testing.assert_close(result.cpu(), expected.unsqueeze(1) if keepdim else expected, atol=0, rtol=2 * torch.finfo(dtype).eps)
    if rows == 1:
        pointers = {t.untyped_storage().data_ptr() for t in (sparse, *first_outputs)}
        assert len(pointers) == 4

    # Rows and columns have different values even when their extents coincide.
    x = torch.arange(columns, dtype=dtype).repeat(2, rows, 1)
    x[1].neg_()
    x[0, ::3] += 1
    x[0, 0, 0], x[0, :, 1], x[0, -1, 2] = float("nan"), float("-inf"), float("inf")
    x[1, :, 1], x[1, -1, 1] = -0.0, 0.0
    x[1, :, 2], x[1, 0, 2] = 0.0, -0.0
    x[1, :, 4], x[1, -1, 4] = -8, -3
    x[1, :, 5], x[1, 0, 5], x[1, -1, 5] = 0.0, 8, -8
    if dtype == torch.float32:
        # Two signs of the smallest subnormal and values near the normal boundary.
        boundary_bits = torch.tensor([1, -0x7FFFFFFF, 0x007FFFFF, 0x00800001], dtype=torch.int32)
        x[0, :, 3:7] = boundary_bits.view(torch.float32)
        x[1, :, 6], x[1, -1, 6] = 0, torch.finfo(dtype).tiny
    all_negative_zero = ((x == 0) & x.signbit()).all(dim, keepdim=keepdim)
    x = x.to("npu")
    for op, actual, expected in zip(("sum", "mean", "amax"), compiled(x), model(x), strict=True):
        actual, expected = actual.cpu(), expected.cpu()
        torch.testing.assert_close(actual, expected, equal_nan=True, atol=0, rtol=2 * torch.finfo(dtype).eps)
        if dtype == torch.float32 and op == "mean":
            assert torch.equal(actual.reshape(2, columns)[0, 3:5].view(torch.int32), boundary_bits[:2])
        zeros = expected == 0
        if op != "amax" and rows > 1:
            # CANN's sum and mean may preserve -0 for an all-negative-zero column.
            zeros &= ~(all_negative_zero & expected.signbit())
        assert torch.equal(actual[zeros].signbit(), expected[zeros].signbit()), op
    if rows == 1:
        for result in first_outputs:
            torch.testing.assert_close(result, sparse if keepdim else sparse.squeeze(1))

    rules = {"middle_axis_max", "middle_axis_sum"}
    if rows > 1:  # A singleton mean divides by one and lowers to a sum.
        rules.add("middle_axis_mean")
    _assert_graph_kernels(reports, kernels, execution_backend, rules)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("policy", ["conservative", "ordered"])
@pytest.mark.parametrize("dim", [-1, -2], ids=["last_axis", "middle_axis"])
def test_torch_compile_long_softmax(dim, policy, target, execution_backend, monkeypatch):
    def model(x):
        return x.softmax(dim)

    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend, partition_policy=policy))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)

    x = torch.linspace(-3, 3, 16385, dtype=torch.float32).repeat(2, 1)
    if dim == -2:
        x = torch.stack((x, -x, 0.5 * x), dim=-1)
        all_inf = (1, slice(None), 0)
        prefix = "middle_axis"
    else:
        all_inf = (1, slice(None))
        prefix = "last_axis"
    x[all_inf].fill_(float("-inf"))
    x = x.to("npu")
    for values in (torch.ones_like(x), x):
        actual = compiled(values).cpu()
        expected = model(values).cpu()
        torch.testing.assert_close(actual, expected, equal_nan=True, rtol=2e-6, atol=0)
    assert actual[all_inf].isnan().all()
    _assert_graph_kernels(reports, kernels, execution_backend, {f"{prefix}_max", f"{prefix}_sum"})


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
def test_graph_preserves_current_stream_and_previous_outputs(target, execution_backend, monkeypatch):
    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend))
    compiled = torch.compile(_model, backend=backend, fullgraph=True)
    x = torch.ones(65537, device="npu")[1:]
    bias = torch.ones_like(x)
    previous = compiled(x, bias)
    saved = previous.clone()
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        x.fill_(3)
        bias.fill_(2)
        current = compiled(x, bias)
    torch.npu.current_stream().wait_stream(stream)
    torch.testing.assert_close(previous, saved)
    torch.testing.assert_close(current, torch.full_like(x, 10))
    assert all(partition.compiled_calls == 2 and not partition.fallback_calls for partition in reports[-1].partitions)
    _assert_kernel_backends(kernels, execution_backend)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
def test_unsupported_pure_operator_stays_in_torch_between_partitions(target, execution_backend, monkeypatch):
    def model(x, bias):
        return torch.relu(x + bias) + torch.sin(bias)

    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend))
    compiled = torch.compile(model, backend=backend, fullgraph=True)
    x, bias = (torch.randn(65, device="npu") for _ in range(2))
    torch.testing.assert_close(compiled(x, bias), model(x, bias))
    assert reports[-1].partitions
    assert all(partition.compiled for partition in reports[-1].partitions)
    _assert_kernel_backends(kernels, execution_backend)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_fused_vector_chain_keeps_no_gm_intermediate(dtype, target, execution_backend):
    x = torch.randn(7, 65, device="npu", dtype=dtype)
    bias = torch.randn(65, device="npu", dtype=dtype)
    mod = fx_to_relax(torch.fx.symbolic_trace(_model), [x, bias])
    fused = make_fusion_candidate(mod)
    runner = build_runner(fused, _config(target, execution_backend))

    validate_runner(runner, _model, [x, bias])
    assert kernel_count(mod) == 3 and runner.kernel_count == 1
    _assert_kernel_backends(runner.kernels.values(), execution_backend)
    for kernel in runner.kernels.values():
        func = kernel.prim_func
        buffers = list(func.buffer_map.values())
        assert len(buffers) == 3  # Two graph inputs and the final output.


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize(
    "case,dtype",
    [
        ("sum", torch.float16),
        ("mean", torch.bfloat16),
        ("amax", torch.float32),
        ("softmax", torch.float16),
        ("softmax", torch.bfloat16),
        ("softmax", torch.float32),
        ("rmsnorm", torch.float16),
        ("rmsnorm", torch.bfloat16),
        ("gemm", torch.float16),
        ("gemm", torch.bfloat16),
    ],
)
def test_torch_compile_operator_graphs(case, dtype, target, execution_backend, monkeypatch):
    def model(x, weight):
        if case == "sum":
            return x.sum(-1)
        if case == "mean":
            return x.mean(-1)
        if case == "amax":
            return x.amax(-1)
        if case == "softmax":
            return x.softmax(-1)
        if case == "rmsnorm":
            value = x.float()
            value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-5)
            return value.to(dtype) * weight
        return x @ weight

    shape = (32, 64) if case == "gemm" else (7, 128)
    weight_shape = (64, 64) if case == "gemm" else (128,)
    inputs = [torch.randn(shape, device="npu", dtype=dtype), torch.randn(weight_shape, device="npu", dtype=dtype)]
    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend))
    compiled = torch.compile(model, backend=backend, fullgraph=True)
    actual = compiled(*inputs)
    torch.testing.assert_close(actual, model(*inputs), rtol=2e-2, atol=2e-2)
    assert reports[-1].partitions
    assert all(partition.compiled and not partition.fallback_calls for partition in reports[-1].partitions)
    _assert_kernel_backends(kernels, execution_backend)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize(
    "m,n,k,dtype,policy,epilogue",
    [
        pytest.param(15, 16, 16, torch.float16, "ordered", False, id="m15"),
        pytest.param(16, 16, 16, torch.bfloat16, "conservative", False, id="aligned16"),
        pytest.param(17, 16, 16, torch.bfloat16, "conservative", True, id="m17"),
        pytest.param(16, 15, 16, torch.bfloat16, "ordered", True, id="n15"),
        pytest.param(16, 17, 16, torch.float16, "conservative", False, id="n17"),
        pytest.param(16, 16, 15, torch.float16, "conservative", True, id="k15"),
        pytest.param(16, 16, 17, torch.bfloat16, "ordered", False, id="k17"),
        pytest.param(17, 19, 33, torch.float16, "ordered", False, id="three_tails"),
        pytest.param(17, 19, 33, torch.bfloat16, "conservative", True, id="three_tails_bias_relu"),
        pytest.param(3, 1, 257, torch.float32, "ordered", False, id="matvec_tail"),
        pytest.param(35, 1, 4096, torch.float32, "conservative", False, id="matvec_multi_tile"),
    ],
)
def test_torch_compile_gemm_tails(m, n, k, dtype, policy, epilogue, target, execution_backend, monkeypatch):
    def model(a, b, bias):
        return torch.relu(torch.matmul(other=b, input=a) + bias)

    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend, partition_policy=policy))
    compiled = torch.compile(model if epilogue else torch.mm, backend=backend, fullgraph=True, dynamic=False)

    a = torch.zeros(m, k, dtype=dtype)
    b = torch.zeros(k, n, dtype=dtype)
    a[-1, 0], a[-1, -1] = 1, 2
    b[0, -1], b[-1, -1] = 4, 3
    expected = torch.zeros(m, n, dtype=dtype)
    expected[-1, -1] = 10  # 1 * 4 + 2 * 3, crossing the last K tile for K=33.
    args = [a, b, torch.zeros(n, dtype=dtype)] if epilogue else [a, b]
    actual = compiled(*(arg.to("npu") for arg in args))
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    generator = torch.Generator().manual_seed(23)
    a = torch.randint(-2, 3, (m, k), generator=generator).to(dtype)
    b = torch.randint(-2, 3, (k, n), generator=generator).to(dtype)
    expected = (a.float() @ b.float()).to(dtype)
    args = [a, b]
    if epilogue:
        bias = torch.randint(-2, 3, (n,), generator=generator).to(dtype)
        args.append(bias)
        expected = torch.relu(expected + bias)
    actual = compiled(*(arg.to("npu") for arg in args))
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    _assert_graph_kernels(reports, kernels, execution_backend, {"gemm"})


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
def test_fp32_pairwise_sums_after_warmup(target, execution_backend, monkeypatch):
    def model(x, a, b):
        return x.sum(1), a @ b

    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    gen = torch.Generator().manual_seed(42)
    x, a, b = (torch.randn(shape, generator=gen).to("npu") for shape in ((2, 4, 257), (35, 4096), (4096, 1)))
    torch.testing.assert_close(compiled(x, a, b), model(x, a, b), rtol=1e-4, atol=1e-4)

    # Small terms disappear if the same lane repeatedly adds them to a large partial sum.
    x[:, 0], x[:, 2], x[:, 1::2] = 16384, -16384, 0.0008
    a.zero_()
    a[:, 0], a[:, 2] = 128, -128
    a[:, 256::256] = a[:, 257::256] = 2**-17
    b.fill_(1)
    torch.testing.assert_close(compiled(x, a, b), model(x, a, b), rtol=1e-4, atol=1e-4)
    _assert_graph_kernels(reports, kernels, execution_backend, {"middle_axis_sum", "gemm"})


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_torch_compile_gemm_singleton_k(dtype, target, execution_backend, monkeypatch):
    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend, partition_policy="ordered"))
    compiled = torch.compile(torch.mm, backend=backend, fullgraph=True, dynamic=False)

    special = torch.tensor([-0.0, 0.0, -2.0, 1.5, float("-inf"), float("inf"), float("nan")], dtype=dtype)
    a = special.repeat(3)[:17].view(17, 1).to("npu")
    b = special.repeat(3)[:19].view(1, 19).to("npu")
    for lhs, rhs in ((torch.ones_like(a), torch.full_like(b, -2)), (a, b)):
        _assert_exact_values(compiled(lhs, rhs).cpu(), torch.mm(lhs, rhs).cpu())
    _assert_graph_kernels(reports, kernels, execution_backend, {"gemm"} if dtype == torch.bfloat16 else set())
    if dtype == torch.float16:
        (kernel,) = kernels
        assert kernel.prim_func.attrs.get("tl.graph_vector_width") is not None


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize(
    "batch,m,k,n,dtype,policy,entry",
    [
        pytest.param(3, 17, 33, 19, torch.float16, "ordered", "function", id="fp16_tails"),
        pytest.param(3, 17, 33, 19, torch.bfloat16, "conservative", "method", id="bf16_tails"),
        pytest.param(1, 16, 32, 16, torch.bfloat16, "ordered", "aten", id="aligned_single_batch"),
        pytest.param(3, 1, 17, 1, torch.float16, "ordered", "function", id="singleton_mn"),
    ],
)
def test_torch_compile_bmm(batch, m, k, n, dtype, policy, entry, target, execution_backend, monkeypatch):
    def model(a, b):
        if entry == "method":
            return a.bmm(b)
        if entry == "aten":
            return torch.ops.aten.bmm.default(a, b)
        return torch.bmm(mat2=b, input=a)

    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend, partition_policy=policy))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)

    # Both operands vary by batch. The only nonzero output is in the final tile.
    a = torch.zeros(batch, m, k, dtype=dtype)
    b = torch.zeros(batch, k, n, dtype=dtype)
    batch_ids = torch.arange(batch, dtype=dtype)
    a[:, -1, 0], a[:, -1, -1] = batch_ids + 1, 2
    b[:, 0, -1], b[:, -1, -1] = 4, batch_ids + 3
    expected = torch.zeros(batch, m, n, dtype=dtype)
    expected[:, -1, -1] = 10 + 6 * batch_ids
    torch.testing.assert_close(compiled(a.to("npu"), b.to("npu")).cpu(), expected, rtol=0, atol=0)

    generator = torch.Generator().manual_seed(23)
    a = torch.randint(-2, 3, (batch, m, k), generator=generator).to(dtype)
    b = torch.randint(-2, 3, (batch, k, n), generator=generator).to(dtype)
    # A narrow accumulator would lose the unit between these two large terms.
    large = 2 / torch.finfo(dtype).eps
    a[:, 0, :] = 0
    a[:, 0, 0], a[:, 0, 1], a[:, 0, -1] = large, 1, -large
    b[:, 0, 0], b[:, 1, 0], b[:, -1, 0] = 1, 1, 1
    a, b = a.to("npu"), b.to("npu")
    expected = torch.bmm(a, b).cpu()
    assert (expected[:, 0, 0] == 1).all()
    torch.testing.assert_close(compiled(a, b).cpu(), expected, rtol=0, atol=0)
    _assert_graph_kernels(reports, kernels, execution_backend, {"batched_gemm"})
    assert sum(kernel.prim_func.attrs.get("tl.graph_schedule") == "batched_gemm" for kernel in kernels) == 1


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("batch,dtype,policy", [(1, torch.float16, "conservative"), (3, torch.bfloat16, "ordered")])
def test_torch_compile_bmm_singleton_k(batch, dtype, policy, target, execution_backend, monkeypatch):
    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend, partition_policy=policy))
    compiled = torch.compile(torch.bmm, backend=backend, fullgraph=True, dynamic=False)

    info = torch.finfo(dtype)
    special = torch.tensor([-0.0, 0.0, -2.0, 1.5, float("-inf"), float("inf"), float("nan"), info.tiny, info.tiny * info.eps], dtype=dtype)
    a = special.repeat(batch * 3)[: batch * 17].view(batch, 17, 1).to("npu")
    b = special.roll(2).repeat(batch * 3)[: batch * 19].view(batch, 1, 19).to("npu")
    for lhs, rhs in ((torch.full_like(a, -0.0), torch.ones_like(b)), (a, b)):
        _assert_exact_values(compiled(lhs, rhs).cpu(), torch.bmm(lhs, rhs).cpu())
    _assert_graph_kernels(reports, kernels, execution_backend, set())


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
def test_fused_cube_vector_graph_has_one_kernel(target, execution_backend):
    def model(x, weight, bias):
        return torch.relu(x @ weight + bias)

    dtype = torch.bfloat16
    inputs = [
        torch.randn(32, 64, device="npu", dtype=dtype),
        torch.randn(64, 64, device="npu", dtype=dtype),
        torch.randn(64, device="npu", dtype=dtype),
    ]
    mod = fx_to_relax(torch.fx.symbolic_trace(model), inputs)
    fused = make_fusion_candidate(mod)
    runner = build_runner(fused, _config(target, execution_backend))
    validate_runner(runner, model, inputs)
    assert runner.kernel_count == 1
    _assert_kernel_backends(runner.kernels.values(), execution_backend)
    (kernel,) = runner.kernels.values()
    assert ("pto.mte_l0c_ub(" if target == "pto" else "asc_copy_l0c2ub") in kernel.get_kernel_source()


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
def test_profiled_torch_compile_records_fusion_decision(target, execution_backend, monkeypatch):
    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend, fusion="profile"))
    compiled = torch.compile(_model, backend=backend, fullgraph=True)
    x = torch.randn(65536, device="npu")
    bias = torch.randn_like(x)
    torch.testing.assert_close(compiled(x, bias), _model(x, bias))
    (partition,) = reports[-1].partitions
    assert partition.compiled and not partition.fallback_calls
    assert partition.fusion_decision is not None
    assert partition.kernel_count == (1 if partition.fusion_decision.accepted else 3)
    _assert_kernel_backends(kernels, execution_backend)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize(
    "env_target,options,expected_adapter",
    [
        pytest.param("pto", {"target": "ascendc"}, "tvm_ffi", id="explicit-ascendc"),
        pytest.param("ascendc", {"target": "pto"}, "pto", id="explicit-pto", marks=pytest.mark.pto),
        pytest.param("pto", {}, "pto", id="environment-pto", marks=pytest.mark.pto),
        pytest.param("ascendc", {"target": "pto", "execution_backend": "pto"}, "pto", id="explicit-pto-adapter", marks=pytest.mark.pto),
    ],
)
def test_public_torch_compile_target_selection(monkeypatch, env_target, options, expected_adapter):
    torch._dynamo.reset()
    monkeypatch.setenv("TILELANG_DEFAULT_TARGET", env_target)
    kernels = _capture_kernels(monkeypatch)
    compiled = torch.compile(
        _model,
        backend="tilelang",
        fullgraph=True,
        options={**options, "strict": True},
    )
    x = torch.randn(7, 65, device="npu")
    bias = torch.randn(65, device="npu")

    actual = compiled(x, bias)
    torch.testing.assert_close(actual, _model(x, bias))
    assert len(kernels) == 3
    _assert_kernel_backends(kernels, expected_adapter)
    if options.get("target") == "ascendc":
        assert all(kernel.backend_context.target.attrs["mcpu"] == "dav-3510" for kernel in kernels)


_SCALAR_CASES = [
    (case, dtype)
    for case in ("mul_scalar", "rmul_scalar", "add_scalar", "sub_scalar", "div_scalar", "mean_dtype")
    for dtype in (torch.float16, torch.bfloat16)
] + [
    (case, dtype)
    for case in ("mul_zero", "mul_negative_zero", "add_zero", "sub_negative_zero", "zero_div")
    for dtype in (torch.float16, torch.bfloat16, torch.float32)
]


def _scalar_case(case, dtype):
    scalar = 1.0004 if dtype == torch.float16 else 1.003
    first = torch.zeros(8, dtype=dtype, device="npu")
    later = torch.full_like(first, 1000)
    if case == "mul_scalar":
        return lambda x: x * scalar - x, first, later
    if case == "rmul_scalar":
        return lambda x: scalar * x - x, first, later
    if case == "add_scalar":
        return lambda x: x + scalar, first, torch.full_like(first, -1)
    if case == "sub_scalar":
        return lambda x: x - scalar, first, torch.ones_like(first)
    if case == "div_scalar":
        return lambda x: x / scalar - x, first, later
    if case == "mean_dtype":
        first = torch.zeros(1, 2, device="npu")
        values = [[65520.0, -65520.0]] if dtype == torch.float16 else [[1.004, -1.0]]
        return lambda x: x.mean(-1, dtype=dtype), first, torch.tensor(values, device="npu")
    model = {
        "mul_zero": lambda x: x * 0.0,
        "mul_negative_zero": lambda x: x * -0.0,
        "add_zero": lambda x: x + 0.0,
        "sub_negative_zero": lambda x: x - -0.0,
        "zero_div": lambda x: 0.0 / x,
    }[case]
    first = torch.ones_like(first)
    later = torch.tensor([float("inf"), -float("inf"), float("nan"), -1.0, 1.0, -0.0, 0.0, 2.0], dtype=dtype, device="npu")
    return model, first, later


def _assert_exact_values(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    zeros = (actual == 0) & (expected == 0)
    assert torch.equal(torch.signbit(actual)[zeros], torch.signbit(expected)[zeros])


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("case,dtype", _SCALAR_CASES)
def test_torch_compile_scalar_semantics_after_plan_reuse(case, dtype, target, execution_backend):
    torch._dynamo.reset()
    model, first, later = _scalar_case(case, dtype)
    backend, reports = _capture_backend(_config(target, execution_backend))
    compiled = torch.compile(model, backend=backend, fullgraph=True)
    with torch.no_grad():
        _assert_exact_values(compiled(first), model(first))
        _assert_exact_values(compiled(later), model(later))
    assert len(reports) == 1
    assert reports[0].partitions
    assert all(part.compiled_calls == 2 and not part.fallback_calls for part in reports[0].partitions)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("case,dtype", [(case, dtype) for case, dtype in _SCALAR_CASES if case != "mean_dtype"])
def test_fused_scalar_semantics(case, dtype, target, execution_backend):
    model, first, later = _scalar_case(case, dtype)
    mod = fx_to_relax(torch.fx.symbolic_trace(model), (first,))
    runner = build_runner(make_fusion_candidate(mod), _config(target, execution_backend))
    assert runner.kernel_count == 1
    with torch.no_grad():
        _assert_exact_values(runner(first), model(first))
        _assert_exact_values(runner(later), model(later))


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
def test_ordered_decode_steps_share_mutated_cache(target, execution_backend, monkeypatch):
    def step(cache, overlapping):
        before = cache.square()
        view = overlapping[1:]
        old_window = torch.relu(view)
        view.add_(1)
        after = cache + cache
        return before, after, view, old_window

    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    config = _config(target, execution_backend, partition_policy="ordered")
    backend, reports = _capture_backend(config)
    compiled = torch.compile(step, backend=backend, fullgraph=True, dynamic=False)
    cache = torch.arange(65, device="npu", dtype=torch.float32)
    expected = cache.clone()
    saved = []
    for _ in range(2):
        actual = compiled(cache, cache[1:])
        torch.testing.assert_close(actual, step(expected, expected[1:]))
        torch.testing.assert_close(cache, expected)
        assert actual[2].storage_offset() == 2
        assert actual[2].untyped_storage().data_ptr() == cache.untyped_storage().data_ptr()
        saved.extend((value, value.clone()) for value in (actual[0], actual[3]))
    torch.npu.synchronize()
    for output, previous in saved:
        torch.testing.assert_close(output, previous)
    report, = reports
    assert not report.fallback_reason and report.native_nodes
    assert len(report.partitions) == 3
    assert all(p.compiled and p.kernel_count > 0 and p.compiled_calls == 2 and p.fallback_calls == 0 for p in report.partitions)
    _assert_kernel_backends(kernels, execution_backend)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("use_out", [False, True], ids=["default", "out"])
def test_view_copy_preserves_independent_storage_and_writes(use_out):
    def model(x, buf):
        if use_out:
            copied = torch.ops.aten.view_copy.out(x, [2, 16], out=buf)
        else:
            copied = torch.ops.aten.view_copy.default(x, [2, 16])
            copied.add_(1)
        # A standalone view can bypass partitioning and hide a lost write.
        return copied, torch.relu(x)

    torch._dynamo.reset()
    backend, reports = _capture_backend(_config("ascend", "tvm_ffi", partition_policy="ordered"))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.inference_mode():
        for shift in range(2):
            x = torch.arange(-16 + shift, 16 + shift, device="npu", dtype=torch.float32).view(4, 8)
            buf = torch.full((2, 16), -99.0, device="npu")
            ref_x, ref_buf = x.clone(), buf.clone()
            expected = model(ref_x, ref_buf)
            actual = compiled(x, buf)
            torch.testing.assert_close((x, buf), (ref_x, ref_buf))
            torch.testing.assert_close(actual, expected, check_stride=True)
            assert actual[0].untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
            if use_out:
                assert actual[0].data_ptr() == buf.data_ptr()
    (report,) = reports
    assert report.partitions and all(p.compiled and p.compiled_calls == 2 and not p.fallback_calls for p in report.partitions)


@tilelang.testing.requires_ascend
def test_addmm_zero_alpha_preserves_independent_output():
    def model(bias, x, weight):
        return torch.addmm(bias, x, weight, alpha=0, beta=1), torch.relu(x)

    torch._dynamo.reset()
    backend, reports = _capture_backend(_config("ascend", "tvm_ffi", partition_policy="ordered"))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.inference_mode():
        for shift in range(2):
            bias = torch.full((4, 16), 2.0 + shift, device="npu")
            x = torch.arange(-32 + shift, 32 + shift, device="npu", dtype=torch.float32).view(4, 16)
            weight = torch.ones(16, 16, device="npu")
            ref_bias = bias.clone()
            expected = model(ref_bias, x.clone(), weight.clone())
            actual = compiled(bias, x, weight)
            torch.testing.assert_close(actual, expected, check_stride=True)
            actual[0].add_(1)
            torch.testing.assert_close(bias, ref_bias)
            assert actual[0].untyped_storage().data_ptr() != bias.untyped_storage().data_ptr()
    (report,) = reports
    (part,) = report.partitions
    assert part.compiled and part.kernel_count == 1 and part.compiled_calls == 2 and not part.fallback_calls
    (native,) = report.native_nodes
    assert native.target.endswith(".addmm")


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("beta", [1, 0])
def test_addmm_keyword_operands_compile(beta):
    def model(bias, x, weight):
        return torch.addmm(mat2=weight, input=bias, mat1=x, beta=beta)

    torch._dynamo.reset()
    backend, reports = _capture_backend(_config("ascend", "tvm_ffi", partition_policy="ordered"))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.inference_mode():
        x = torch.arange(256, dtype=torch.float32, device="npu").view(16, 16) % 7
        weight = torch.arange(256, dtype=torch.float32, device="npu").view(16, 16) % 5
        for shift in range(2):
            bias = torch.full((16,), float("nan") if beta == 0 else 2.0 + shift, device="npu")
            x.add_(1)
            expected = model(bias, x, weight)
            torch.testing.assert_close(compiled(bias, x, weight), expected, check_stride=True)
    (report,) = reports
    (part,) = report.partitions
    assert not report.native_nodes and part.compiled and part.compiled_calls == 2 and not part.fallback_calls


@tilelang.testing.requires_ascend
def test_addmm_small_scales_on_cached_inputs():
    def model(bias, x, weight):
        product = torch.addmm(bias, x, weight, alpha=1e-7, beta=0)
        shifted = torch.addmm(bias, x, weight, beta=1e-7)
        return product, shifted, torch.relu(x)

    torch._dynamo.reset()
    backend, reports = _capture_backend(_config("ascend", "tvm_ffi", partition_policy="ordered"))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.inference_mode():
        # Zero inputs let an invalid multiply-based decomposition pass first-call validation.
        for a, b in [(0.0, 0.0), (1e10, 0.0), (0.0, 1e10)]:
            x = torch.full((16, 16), a, device="npu")
            bias = torch.full_like(x, b)
            weight = torch.eye(16, device="npu")
            torch.testing.assert_close(compiled(bias, x, weight), model(bias, x, weight))
    (report,) = reports
    (part,) = report.partitions
    assert part.compiled_calls == 3 and not part.fallback_calls
    assert len(report.native_nodes) == 2 and all(n.target.endswith(".addmm") for n in report.native_nodes)


@pytest.mark.parametrize("bias", [True, False])
def test_linear_nt_single_call(bias):
    def linear(x, w, b):
        return torch.nn.functional.linear(input=x, weight=w, bias=b if bias else None)

    args = [torch.randn(4, 13), torch.randn(64, 13), torch.randn(64)]
    mod = fx_to_relax(torch.fx.symbolic_trace(linear), args)
    assert kernel_count(mod) == 1
    assert "linear_nt" in mod


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("width,bias", [(64, True), (64, False), (1, True)])
def test_linear_nt_live_weights(width, bias):
    torch._dynamo.reset()
    backend, reports = _capture_backend(_config("ascend", "tvm_ffi", partition_policy="ordered"))
    layer = torch.nn.Linear(13, width, bias=bias, device="npu").eval()
    x = torch.randn(4, 13, device="npu")
    compiled = torch.compile(layer, backend=backend, fullgraph=True, dynamic=False)
    with torch.inference_mode():
        torch.testing.assert_close(compiled(x), layer(x))
        layer.weight.neg_()
        if bias:
            layer.bias.add_(1)
        torch.testing.assert_close(compiled(x), layer(x))
    (report,) = reports
    (part,) = report.partitions
    assert part.kernel_count == 1 and part.compiled_calls == 2 and not part.fallback_calls


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("dtype,policy,with_bias", [
    (torch.float16, "conservative", False),
    (torch.bfloat16, "ordered", False),
    (torch.bfloat16, "ordered", True),
])
def test_linear_rounds_before_float_on_reuse(dtype, policy, with_bias):
    def model(x, weight, bias):
        return torch.nn.functional.linear(x, weight, bias).float()

    torch._dynamo.reset()
    backend, reports = _capture_backend(_config("ascend", "tvm_ffi", partition_policy=policy))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.inference_mode():
        x = torch.zeros(16, 16, dtype=dtype, device="npu")
        weight = torch.full_like(x, 128)
        bias = torch.zeros(16, dtype=dtype, device="npu") if with_bias else None
        torch.testing.assert_close(compiled(x, weight, bias), model(x, weight, bias))
        # A quarter-ULP increment disappears at 128 but survives cancellation by bias.
        x[0, 0], x[0, 1] = 1, torch.finfo(dtype).eps / 4
        x[1].fill_(128)  # The FP16 output overflows before conversion back to FP32.
        if bias is not None:
            bias[1] = -128
        torch.testing.assert_close(compiled(x, weight, bias), model(x, weight, bias), rtol=0, atol=0)
    (report,) = reports
    (part,) = report.partitions
    assert not report.native_nodes and part.compiled_calls == 2 and not part.fallback_calls
    if not with_bias:
        # The two calls are the NT projection and its downstream FP32 cast.
        assert part.kernel_count == 2
        assert any(kernel.name.startswith("linear_nt") for kernel in part.kernels)
        assert not any("transpose" in kernel.name for kernel in part.kernels)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("policy", ["conservative", "ordered"])
@pytest.mark.parametrize("dtype,residual", [(torch.bfloat16, True), (torch.float16, False)])
def test_autocast_linear_preserves_rounding_after_warmup(policy, dtype, residual):
    def model(x, w, r):
        y = torch.nn.functional.linear(x, w)
        return y + r if residual else torch.relu(y.float())

    torch._dynamo.reset()
    backend, reports = _capture_backend(_config("ascend", "tvm_ffi", partition_policy=policy))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.inference_mode(), torch.autocast("npu", dtype=dtype):
        x = torch.zeros(16, 16, device="npu")
        w, r = torch.ones_like(x), torch.ones_like(x)
        torch.testing.assert_close(compiled(x, w, r), model(x, w, r))
        # The first operand rounds to 1 before the dot product, cancelling the second.
        x[:, 0], x[:, 1] = 1 + torch.finfo(dtype).eps / 4, -1
        torch.testing.assert_close(compiled(x, w, r), model(x, w, r), rtol=0, atol=0)
    (report,) = reports
    (part,) = report.partitions
    assert "linear" not in part.node_names
    assert part.compiled_calls == 2 and not part.fallback_calls


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("op,dtype", [
    pytest.param(lambda x: x.sum(1), torch.bfloat16, id="sum"),
    pytest.param(lambda x: x.softmax(-1), torch.bfloat16, id="softmax"),
    pytest.param(lambda x: x.exp(), torch.float16, id="exp"),
    pytest.param(lambda x: x.pow(2), torch.bfloat16, id="pow"),
    pytest.param(lambda x: x.square(), torch.bfloat16, id="square"),
    pytest.param(lambda x: x.rsqrt(), torch.float16, id="rsqrt"),
])
def test_autocast_intermediate_before_view_and_cast(op, dtype):
    def model(x):
        return op(x).view(-1).float()

    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target="ascend", execution_backend="tvm_ffi"))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.inference_mode(), torch.autocast("npu", dtype=dtype):
        x = torch.zeros(2, 4, 128, dtype=dtype, device="npu")
        # Unannotated direct FX imports must respect the live autocast context too.
        with pytest.raises(UnsupportedGraphError, match="autocast"):
            fx_to_relax(torch.fx.symbolic_trace(model), (x,))
        torch.testing.assert_close(compiled(x), model(x))
        x.copy_(torch.randn(x.shape, generator=torch.Generator().manual_seed(123)).abs())
        x[0, 0, 0] = 12  # Finite in FP32, but exp(12) overflows FP16.
        assert op(x).dtype == torch.float32
        torch.testing.assert_close(compiled(x), model(x))
    (report,) = reports
    (part,) = report.partitions
    assert part.fallback_calls == 2 and "dtype" in part.fallback_reason


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("dtype", [None, torch.float32, torch.bfloat16])
def test_matching_reduction_dtype_still_compiles(dtype):
    def model(x):
        return x.sum(1, dtype=dtype).view(-1).float()

    torch._dynamo.reset()
    backend, reports = _capture_backend(_config("ascend", "tvm_ffi"))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.inference_mode(), torch.autocast("npu", dtype=torch.bfloat16, enabled=dtype is not None):
        x = torch.zeros(2, 4, 128, device="npu", dtype=torch.bfloat16)
        x[:, 0], x[:, 1] = 1, 2**-8
        torch.testing.assert_close(compiled(x), model(x), rtol=0, atol=0)
    (report,) = reports
    (part,) = report.partitions
    assert part.compiled_calls == 1 and not part.fallback_calls


@tilelang.testing.requires_ascend
def test_profile_retries_linear_relu_after_full_fusion_failure(monkeypatch):
    import torch_tilelang.fusion as fusion

    def reject_full_fusion(mod):
        raise RuntimeError("unsupported adjacent group")

    torch._dynamo.reset()
    monkeypatch.setattr(fusion, "make_fusion_candidate", reject_full_fusion)
    backend, reports = _capture_backend(_config("ascend", "tvm_ffi", fusion="profile", partition_policy="ordered"))
    model = torch.nn.Sequential(torch.nn.Linear(13, 64), torch.nn.ReLU()).eval().to("npu")
    x = torch.randn(4, 13, device="npu")
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.inference_mode():
        torch.testing.assert_close(compiled(x), model(x))
    (part,) = reports[-1].partitions
    assert part.compiled and not part.fallback_calls
    decision = part.fusion_decision
    assert "Linear + ReLU retry" in decision.reason and "unsupported adjacent group" in decision.reason
    assert decision.candidate_device_ms
    assert part.kernel_count == (1 if decision.accepted else 2)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("fusion", ["off", "profile"])
def test_bmm_transpose_reads_updated_storage(fusion):
    def interaction(x, y):
        rhs = torch.transpose(y, 1, 2)
        y.add_(1)
        return torch.relu(torch.bmm(x, rhs))

    torch._dynamo.reset()
    backend, reports = _capture_backend(_config("ascend", "tvm_ffi", partition_policy="ordered", fusion=fusion))
    compiled = torch.compile(interaction, backend=backend, fullgraph=True, dynamic=False)
    x = torch.ones(2, 3, 16, device="npu")
    y = torch.zeros(2, 5, 16, device="npu")
    reference = y.clone()
    with torch.inference_mode():
        for _ in range(2):
            torch.testing.assert_close(compiled(x, y), interaction(x, reference))
            torch.testing.assert_close(y, reference)
    (report,) = reports
    assert any("transpose" in n.target for n in report.native_nodes)
    assert report.partitions and all(p.compiled_calls == 2 and not p.fallback_calls for p in report.partitions)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("policy", ["conservative", "ordered"])
@pytest.mark.parametrize("same_input", [True, False])
def test_bmm_transposed_rhs_and_view_use_one_kernel(same_input, policy):
    def interaction(x, y):
        lhs = x.view(4, 5, 16)
        rhs = lhs if same_input else y
        return lhs, torch.bmm(lhs, rhs.transpose(1, 2))

    torch._dynamo.reset()
    backend, reports = _capture_backend(_config("ascend", "tvm_ffi", partition_policy=policy))
    compiled = torch.compile(interaction, backend=backend, fullgraph=True, dynamic=False)
    x = torch.randn(4, 80, device="npu")
    y = torch.randn(4, 7, 16, device="npu")
    with torch.inference_mode():
        for _ in range(2):
            actual = compiled(x, y)
            torch.testing.assert_close(actual, interaction(x, y), rtol=1e-4, atol=1e-5)
            assert actual[0].data_ptr() == x.data_ptr()
            x.neg_()
    (report,) = reports
    assert not report.native_nodes
    (part,) = report.partitions
    assert part.kernel_count == 1 and part.compiled_calls == 2 and not part.fallback_calls


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("count,cores,kernels", [
    (2, 32, 1), (3, 8, 1), (4, 32, 1), (7, 2, 4), (8, 32, 1), (9, 3, 3), (9, 32, 1), (33, 32, 2), (33, 56, 1),
])
def test_grouped_bags_live_offsets_and_tables(count, cores, kernels):
    graph = torch.fx.Graph()
    triples = [tuple(graph.placeholder(f"{name}{i}") for name in ("idx", "table", "off"))
               for i in range(count)]
    graph.output(tuple(graph.call_function(torch.nn.functional.embedding_bag, args, {"mode": "sum"})
                       for args in triples))
    model = torch.fx.GraphModule({}, graph)
    inputs = []
    for i in range(count):
        inputs.extend([
            torch.randint(0, 700, (20,), device="npu"),
            torch.randn(800 + i, 16 + i * 17, device="npu"),
            torch.arange(4, device="npu") * 5,
        ])
    mod = fx_to_relax(model, inputs, fuse_bags=True, horizontal_capacity=cores)
    runner = build_runner(mod, _config("ascend", "tvm_ffi", num_cores=cores))
    assert runner.kernel_count == kernels
    for step in range(2):
        torch.testing.assert_close(runner(*inputs), model(*inputs), rtol=1e-4, atol=1e-5)
        for i in range(count):
            idx, table, off = inputs[3 * i:3 * i + 3]
            table.add_(0.1)
            idx.fill_(i + 1)
            off.copy_(torch.tensor([0, i % 15, i % 15, 15], device="npu"))


@tilelang.testing.requires_ascend
def test_indexed_dot_live_repeated_and_negative_indices():
    import operator
    from torch_tilelang.fx_ops import bmm_nt

    graph = torch.fx.Graph()
    x, y, i, j = [graph.placeholder(name) for name in ("lhs", "rhs", "i", "j")]
    scores = graph.call_function(bmm_nt, (x, y))
    graph.output(graph.call_function(operator.getitem, (scores, (slice(None), i, j))))
    gm = torch.fx.GraphModule({}, graph)
    x = torch.randn(4, 5, 16, device="npu")
    y = torch.randn(4, 5, 16, device="npu")
    i, j = torch.tril_indices(5, 5, offset=-1, device="npu")
    # Match independent index buffers. The second row of tril_indices has a storage offset.
    i, j = i.clone(), j.clone()
    mod = fx_to_relax(gm, (x, y, i, j), fuse_gather=True)
    runner = build_runner(mod, _config("ascend", "tvm_ffi"))
    assert runner.kernel_count == 1
    torch.testing.assert_close(runner(x, y, i, j), gm(x, y, i, j), rtol=1e-4, atol=1e-5)
    i.fill_(-1)
    j.fill_(0)
    torch.testing.assert_close(runner(x, y, i, j), gm(x, y, i, j), rtol=1e-4, atol=1e-5)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("sample_device", ["cpu", "npu"])
def test_direct_runner_rechecks_npu_autocast(target, execution_backend, sample_device):
    config = _config(target, execution_backend)
    x = torch.tensor([[1.0, 2**-8], [1.0, 2**-9]], dtype=torch.bfloat16, device="npu")
    gm = torch.fx.symbolic_trace(lambda x: x.sum(1))
    runner = build_runner(fx_to_relax(gm, (x.to(sample_device),)), config)
    torch.testing.assert_close(runner(x), gm(x))
    with torch.autocast("npu", dtype=torch.bfloat16):
        assert gm(x).dtype == torch.float32
        with pytest.raises(UnsupportedGraphError, match="autocast"):
            runner(x)
        explicit = torch.fx.symbolic_trace(lambda x: x.sum(1, dtype=torch.bfloat16))
        fixed = build_runner(fx_to_relax(explicit, (x.to(sample_device),)), config)
        torch.testing.assert_close(fixed(x), explicit(x))
    torch.testing.assert_close(runner(x), gm(x))


@pytest.fixture
def matmul_settings():
    settings = torch.npu.matmul
    if getattr(settings, "cube_math_type", None) is not None:
        pytest.skip("An explicit Cube mode overrides allow_hf32")
    initial = settings.allow_hf32
    try:
        yield settings
    finally:
        settings.allow_hf32 = initial


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("policy", ["conservative", "ordered"])
@pytest.mark.parametrize("initial", [False, True])
def test_fp32_matmul_tracks_hf32_across_calls(matmul_settings, target, execution_backend, policy, initial):
    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target=target, execution_backend=execution_backend, partition_policy=policy))
    compiled = torch.compile(torch.mm, backend=backend, fullgraph=True, dynamic=False)
    x = torch.ones(64, 64, device="npu")
    w = torch.ones_like(x)
    # All ones pass initial validation in either mode. Reuse the same inputs
    # with values that distinguish full FP32 from rounded matrix operands.
    matmul_settings.allow_hf32 = initial
    torch.testing.assert_close(compiled(x, w), x.mm(w))
    (report,) = reports
    (part,) = report.partitions
    assert part.compiled == (not initial)
    x.zero_()
    x[:, 0], x[:, 1] = 1 + 2**-12, -1
    matmul_settings.allow_hf32 = True
    torch.testing.assert_close(compiled(x, w), x.mm(w), atol=0, rtol=0)
    assert "HF32" in part.fallback_reason
    matmul_settings.allow_hf32 = False
    torch.testing.assert_close(compiled(x, w), x.mm(w), atol=0, rtol=0)
    assert len(reports) == 1 and part.compiled and part.fallback_reason is None
    assert (part.compiled_calls, part.fallback_calls) == ((1, 2) if initial else (2, 1))


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("entry", ["dynamo", "unannotated_fx"])
def test_hf32_does_not_invalidate_low_precision_matmul(monkeypatch, matmul_settings, dtype, entry):
    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config("ascend", "tvm_ffi"))
    x = torch.ones(16, 16, device="npu", dtype=dtype)
    w = torch.ones_like(x)
    if entry == "unannotated_fx":
        compiled = backend(torch.fx.symbolic_trace(lambda a, b: a.mm(b)), (x, w))
    else:
        compiled = torch.compile(torch.mm, backend=backend, fullgraph=True, dynamic=False)
    for enabled in (False, True):
        matmul_settings.allow_hf32 = enabled
        torch.testing.assert_close(compiled(x, w), x.mm(w))
    (report,) = reports
    (part,) = report.partitions
    # The result cast may be a separate kernel. Only one plan was compiled.
    assert part.compiled_calls == 2 and len(kernels) == part.kernel_count > 0


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("policy", ["conservative", "ordered"])
def test_hf32_only_invalidates_fp32_matrix_partition(monkeypatch, matmul_settings, policy):
    # Native sin separates the matrix product from a compiled FP32 ReLU.
    def run(x, w):
        return torch.relu(torch.sin(x @ w))

    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(GraphConfig(partition_policy=policy))
    compiled = torch.compile(run, backend=backend, fullgraph=True, dynamic=False)
    args = tuple(torch.ones(64, 64, device="npu") for _ in range(2))
    for enabled in (True, False, True):
        matmul_settings.allow_hf32 = enabled
        torch.testing.assert_close(compiled(*args), run(*args))
    (report,) = reports
    (matrix,) = [p for p in report.partitions if p.fallback_reason]
    (relu,) = [p for p in report.partitions if p.compiled]
    assert "HF32" in matrix.fallback_reason and (matrix.compiled_calls, matrix.fallback_calls) == (1, 2)
    assert (relu.compiled_calls, relu.fallback_calls) == (3, 0)
    assert len(kernels) == 2


@tilelang.testing.requires_ascend
def test_hf32_rejects_incompatible_fixed_and_strict_plans(matmul_settings):
    matmul_settings.allow_hf32 = False
    gm = torch.fx.symbolic_trace(lambda x, w: x @ w)
    args = tuple(torch.ones(64, 64, device="npu") for _ in range(2))
    fixed = build_runner(fx_to_relax(gm, tuple(x.cpu() for x in args)))
    strict = make_backend(GraphConfig(strict=True))(gm, args)
    torch.testing.assert_close(strict(*args), gm(*args))
    matmul_settings.allow_hf32 = True
    with pytest.raises(UnsupportedGraphError, match="HF32"):
        fx_to_relax(gm, args)
    for runner in (strict, fixed):
        with pytest.raises(UnsupportedGraphError, match="HF32"):
            runner(*args)
    matmul_settings.allow_hf32 = False
    for runner in (strict, fixed):
        torch.testing.assert_close(runner(*args), gm(*args))
