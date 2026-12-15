"""Bias-free linear flattens leading dimensions without transpose or copy."""

import pytest
import torch
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from torch_tilelang import UnsupportedGraphError, build_runner, fx_to_relax
from torch_tilelang.frontend import FP32_MATMUL_ATTR, NPU_AUTOCAST_ATTR
from torch_tilelang.fusion import kernel_count
from tests.unit.test_gemm_dma import _plan


def _project(x, w):
    return torch.nn.functional.linear(input=x, weight=w)


@pytest.mark.parametrize("op", [_project, lambda x, w: torch.ops.aten.linear.default(x, w)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(6, 7), (2, 3, 1, 7)])
def test_linear_view_abi(dtype, op, shape):
    args = torch.randn(shape, dtype=dtype), torch.randn(5, 7, dtype=dtype)
    mod = fx_to_relax(torch.fx.symbolic_trace(op), args, matrix_matmul_only=True)
    assert kernel_count(mod) == 1 and "linear_nt" in mod
    attrs = mod["main"].attrs
    assert bool(attrs.get(FP32_MATMUL_ATTR)) == (dtype == torch.float32)
    assert attrs[NPU_AUTOCAST_ATTR] == ("disabled" if dtype == torch.float32 else str(dtype).removeprefix("torch."))
    outputs = []

    def compiler(func, config):
        def project(x, w, out):
            assert x.shape == (6, 7) and x.data_ptr() == args[0].data_ptr()
            assert w.shape == (5, 7) and w.data_ptr() == args[1].data_ptr()
            if len(shape) == 2:
                assert x is args[0]
            outputs.append(out)
            out.copy_(torch.nn.functional.linear(x, w))

        return project

    runner = build_runner(mod, kernel_compiler=compiler)
    with torch.no_grad():
        actual = runner(*args)
        expected = op(*args)
        torch.testing.assert_close(actual, expected, check_stride=True)
        assert actual.data_ptr() == outputs[0].data_ptr()
        assert not actual._is_view() and not expected._is_view()
        actual.detach_()
    assert runner.output_reductions == (True,)
    if len(shape) == 2:
        assert actual is outputs[0]


@pytest.mark.parametrize("policy", ["ordered", "conservative"])
@pytest.mark.parametrize("input_shape, weight_shape, reason", [
    ((3, 4, 1), (2, 1), "signed-zero"),
    ((1, 2, 2**29), (1, 2**29), "row stride"),
    ((2, 2**15, 16), (2**15, 16), "element limit"),
])
def test_batched_linear_rejects_unsafe_shapes(monkeypatch, policy, input_shape, weight_shape, reason):
    _, _, report = _plan(monkeypatch, _project, (input_shape, weight_shape), torch.float32, policy)
    assert not report.partitions
    if policy == "ordered":
        (native,) = report.native_nodes
        assert reason in native.reason


def test_batched_linear_rejects_implicit_cast():
    args = torch.randn(2, 3, 7), torch.randn(4, 7)
    gm = torch.fx.symbolic_trace(_project)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        FakeTensorProp(gm).propagate(*args)
    with pytest.raises(UnsupportedGraphError, match="dtype"):
        fx_to_relax(gm, args)


def test_batched_linear_rejects_custom_view():
    x = torch.randn(2, 3, 7)
    x.view = lambda *args: x
    with pytest.raises(UnsupportedGraphError, match="view dispatch"):
        fx_to_relax(torch.fx.symbolic_trace(_project), (x, torch.randn(4, 7)))
