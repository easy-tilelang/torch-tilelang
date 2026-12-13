"""Check NPU input specialization when storage changes between calls."""

from collections import Counter
from unittest.mock import patch

import pytest
import torch

import tilelang.testing
from torch_tilelang import GraphConfig, build_runner, fx_to_relax
from torch_tilelang.frontend import UnsupportedGraphError

from tests.ascend.test_backend import _BACKENDS, _capture_backend, _capture_kernels, _config


def _mm(x, weight):
    return torch.mm(x, weight)


@pytest.fixture
def matrix_inputs():
    x = torch.eye(32, dtype=torch.float16, device="npu")
    weight = torch.arange(1024, dtype=x.dtype, device=x.device).reshape(32, 32)
    return x, weight


def _fractal_nz_weight(weight):
    import torch_npu

    packed = torch_npu.npu_format_cast(weight, 29)
    if int(torch_npu.get_npu_format(packed)) != 29:
        pytest.skip("This device did not materialize FRACTAL_NZ storage")
    assert packed.stride() == weight.stride() and packed.storage_offset() == weight.storage_offset()
    return packed


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("policy", ["conservative", "ordered"])
def test_compiled_mm_rechecks_physical_storage(matrix_inputs, policy, target, execution_backend):
    import torch_npu

    x, weight = matrix_inputs
    packed = _fractal_nz_weight(weight)
    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target=target, execution_backend=execution_backend, partition_policy=policy))
    compiled = torch.compile(_mm, backend=backend, fullgraph=True, dynamic=False)

    expected = torch.mm(x, weight)
    for operand in (weight, packed, weight):
        torch.testing.assert_close(compiled(x, operand), expected, rtol=0, atol=0)
    # The object and Torch strides can stay identical across a format change.
    for fmt in (torch_npu.get_npu_format(packed), torch_npu.get_npu_format(weight)):
        torch_npu.npu_format_cast_(weight, int(fmt))
        assert torch_npu.get_npu_format(weight) == fmt
        torch.testing.assert_close(compiled(x, weight), expected, rtol=0, atol=0)
    (report,) = reports
    (part,) = report.partitions
    assert part.compiled_calls == 3 and part.fallback_calls == 2


@tilelang.testing.requires_ascend
@pytest.mark.skipif(not hasattr(torch._C._autograd, "_get_data_attr"), reason="Requires Dynamo's Tensor.data accessor")
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("packed_weight", [False, True], ids=["nd", "fractal_nz"])
def test_ordered_matmul_plans_parameter_data_storage(matrix_inputs, packed_weight, target, execution_backend):
    class Projection(torch.nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.weight = torch.nn.Parameter(weight, requires_grad=False)

        def forward(self, x):
            return torch.matmul(x + x, self.weight.data)

    x, weight = matrix_inputs
    model = Projection(_fractal_nz_weight(weight) if packed_weight else weight)
    torch._dynamo.reset()
    backend, reports = _capture_backend(_config(target, execution_backend, partition_policy="ordered"))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)

    for activation in (x, -x):
        torch.testing.assert_close(compiled(activation), model(activation), rtol=0, atol=0)

    (report,) = reports
    assert report.fallback_reason is None
    assert all(p.compiled and p.compiled_calls == 2 and p.fallback_calls == 0 for p in report.partitions)
    selected = {target.rsplit(".", 1)[-1] for part in report.partitions for target in part.targets}
    assert "add" in selected
    native_matmuls = [node for node in report.native_nodes if node.target.endswith(".matmul")]
    if packed_weight:
        assert "matmul" not in selected
        (native,) = native_matmuls
        assert "linear NPU storage" in native.reason
    else:
        assert "matmul" in selected
        assert not native_matmuls


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
def test_mm_importer_and_direct_runner_check_physical_storage(matrix_inputs, target, execution_backend):
    x, weight = matrix_inputs
    packed = _fractal_nz_weight(weight)
    gm = torch.fx.symbolic_trace(_mm)
    with pytest.raises(UnsupportedGraphError, match="linear NPU storage"):
        fx_to_relax(gm, (x, packed))
    runner = build_runner(fx_to_relax(gm, (x, weight)), _config(target, execution_backend))
    with pytest.raises(ValueError, match="layout"):
        runner(x, packed)
    torch.testing.assert_close(runner(x, weight), torch.mm(x, weight))


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize("fusion", ["off", "profile"])
def test_cache_hit_queries_physical_format_once_per_tensor(target, execution_backend, fusion, monkeypatch):
    import torch_npu

    # Select the validated one-kernel candidate deterministically on both devices.
    monkeypatch.setattr("torch_tilelang.fusion._measure", lambda runner, *_: float(runner.kernel_count))
    gm = torch.fx.symbolic_trace(lambda x, y: torch.relu(x + y))
    x = torch.randn(128, device="npu")
    y = torch.randn_like(x)
    backend, reports = _capture_backend(_config(target, execution_backend, fusion=fusion))
    run = backend(gm, (x, y))
    torch.testing.assert_close(run(x, y), gm(x, y))
    for inputs in ((x, y), (x, x), (x, y)):
        with patch.object(torch_npu, "get_npu_format", wraps=torch_npu.get_npu_format) as query:
            actual = run(*inputs)
        assert Counter(id(call.args[0]) for call in query.call_args_list) == {id(tensor): 1 for tensor in inputs}
        torch.testing.assert_close(actual, gm(*inputs))
    (part,) = reports[0].partitions
    assert part.compiled_calls == 4 and part.fallback_calls == 0
    if fusion == "profile":
        assert part.fusion_decision.accepted and part.kernel_count == 1
    else:
        assert part.fusion_decision is None and part.kernel_count == 2


@tilelang.testing.requires_ascend
def test_npu_format_guard_falls_back_before_subclass_dispatch():
    class CustomTensor(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if func in (torch.ops.npu.get_npu_format, torch.ops.npu.get_npu_format.default):
                pytest.fail("The kernel layout guard dispatched a format query on a custom tensor")
            return super().__torch_function__(func, types, args, kwargs or {})

    weight = torch.nn.Parameter(torch.ones(8, device="npu"), requires_grad=False)
    custom = weight.detach().as_subclass(CustomTensor)
    graph = torch.fx.symbolic_trace(lambda x: torch.add(x, x))
    config = GraphConfig(target="ascend", execution_backend="tvm_ffi")
    backend, reports = _capture_backend(config)
    run = backend(graph, (weight,))
    for tensor in (weight, custom, weight):
        torch.testing.assert_close(run(tensor), graph(tensor))
    (part,) = reports[0].partitions
    assert part.compiled_calls == 2 and part.fallback_calls == 1

    with pytest.raises(UnsupportedGraphError, match="linear NPU storage"):
        fx_to_relax(graph, (custom,))
    runner = build_runner(fx_to_relax(graph, (weight,)), config)
    with pytest.raises(ValueError, match="layout"):
        runner(custom)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
def test_slices_reuse_runner_within_alignment_class(target, execution_backend, monkeypatch):
    torch._dynamo.reset()
    kernels = _capture_kernels(monkeypatch)
    backend, reports = _capture_backend(_config(target, execution_backend))
    compiled = torch.compile(torch.add, backend=backend, fullgraph=True, dynamic=False)
    base = torch.arange(160, dtype=torch.float16, device="npu")
    bias = torch.ones(128, dtype=base.dtype, device=base.device)
    for offset in (4, 8, 12, 1, 5, 9, 0):
        x = base[offset:offset + 128]
        torch.testing.assert_close(compiled(x, bias), x + bias)

    (report,) = reports
    (part,) = report.partitions
    assert part.compiled_calls == 7 and part.fallback_calls == 0
    # The aligned slices, unaligned slices and unsliced input need three plans.
    assert len(kernels) == 3


@tilelang.testing.requires_ascend
def test_regional_static_guard_rechecks_npu_layout(matrix_inputs):
    from torch_tilelang.layout import make_static_guard

    x, weight = matrix_inputs
    with torch.no_grad():
        guard = make_static_guard((x, weight))
        assert guard is not None
        assert guard((x.clone(), weight.clone()))
        assert not guard((x, weight.t()))
        assert not guard((x, weight.float()))
        assert not guard((x, weight[:16]))
        assert not guard((x, weight._neg_view()))
        assert not guard((x, weight.cpu()))
        assert not guard((x,))
        # Same shape and strides, including an aligned but nonzero offset.
        padded = torch.empty(weight.numel() + 4, dtype=weight.dtype, device="npu")
        for offset in (1, 4):
            shifted = padded[offset:offset + weight.numel()].view_as(weight)
            assert not guard((x, shifted))
            assert make_static_guard((x, shifted)) is None
        with torch.enable_grad():
            assert not guard((x, weight))
        assert not guard((x, _fractal_nz_weight(weight)))
