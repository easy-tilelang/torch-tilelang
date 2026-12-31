"""Verify launch coverage, data movement and numerical behavior of SIMT maps."""

import pytest
import torch
import tilelang.testing
from tilelang import tvm
from tilelang.ascend.analysis import VFChecker
from tvm import tirx

from torch_tilelang import UnsupportedGraphError
from torch_tilelang.device import Schedule, emit
from torch_tilelang.ir import Group, Spec, Value
from tests._ir import nodes
from tests.ascend._programs import single, source
from tests.ascend._targets import TARGETS, compile_kernel, runtime_targets


def _injective(shape, dtype="float32", *, broadcast=False, cast=False, schedule=Schedule()):
    def fn(x, y):
        z = torch.relu(x + y)
        return z.float() if cast else z

    x = torch.empty(shape, dtype=getattr(torch, dtype), device="meta")
    y = torch.empty((shape[-1],), dtype=x.dtype, device="meta") if broadcast else x
    return single(fn, (x, y), schedule)


def _launch(kernel):
    axes = {a.node.thread_tag: int(a.value) for a in nodes(kernel, tirx.AttrStmt) if a.attr_key == "thread_extent"}
    axes.update({loop.thread_binding.thread_tag: int(loop.extent) for loop in nodes(kernel, tirx.For) if loop.thread_binding is not None})
    return axes["blockIdx.x"], axes["threadIdx.x"], int(kernel.attrs["tl.graph_vector_width"])


@pytest.mark.parametrize("cores", [8, 16, 32])
@pytest.mark.parametrize("tail", [0, 1, 4, 256])
def test_long_map_covers_all_iterations_without_exceeding_core_capacity(cores, tail):
    def fn(x):
        for _ in range(8):
            x = x * 0.75 + 1
        return x

    n = cores * 1024 + tail
    x = torch.empty((n,), device="meta")
    for width in (1, 4):
        kernel = single(fn, (x,), Schedule(cores=cores, width=width))
        blocks, threads, lanes = _launch(kernel)
        assert blocks == cores and threads == 256
        assert lanes == (width if n % width == 0 else 1)
        (iteration,) = [loop for loop in nodes(kernel, tirx.For) if loop.kind == tirx.ForKind.SERIAL]
        stride = blocks * threads * lanes
        assert (int(iteration.extent) - 1) * stride < n <= int(iteration.extent) * stride


@pytest.mark.parametrize("size", [1, 8, 127, 128, 512, 5120, 8192])
def test_small_maps_distribute_work_in_complete_warps(size):
    scheduled = _injective((size,), schedule=Schedule(cores=8))
    blocks, threads, lanes = _launch(scheduled)
    assert 1 <= blocks <= 8
    assert 32 <= threads <= 256 and threads % 32 == 0
    assert size <= blocks * threads * lanes


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("fn, shape", [(lambda x: x.relu(), (2**31,)), (lambda x: x.sum(-1), (32767, 65536))])
def test_packed_domain_with_wide_offsets(fn, shape, target):
    # The map exceeds 32-bit indexing. The reduction fits until the last
    # iteration is padded to a full set of blocks.
    x = torch.empty(shape, device="meta")
    scheduled = single(fn, (x,))
    assert ("pto.si64" if target == "pto" else "int64_t") in source(scheduled, target)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("extent,width,packed_loads", [(16385, 1, 0), (16386, 2, 2), (17408, 2, 2), (32768, 2, 1)])
def test_long_row_sum_loads_full_chunks_and_tail(target, extent, width, packed_loads):
    sample = torch.empty((4, extent), device="meta")
    kernel = single(lambda x: x.sum(-1), (sample,))
    assert int(kernel.attrs["tl.graph_vector_width"]) == width
    # Complete chunks share a load site. A packed tail has its own shorter loop.
    packed = "contiguous=2" if target == "pto" else "__gm__ float2*"
    assert source(kernel, target).count(packed) == packed_loads


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("extent", [16386, 17408, 32768])
def test_long_row_sum_preserves_last_pack_across_cast(target, dtype, extent):
    def model(x):
        return x.sum(-1, dtype=torch.float32)

    x = torch.zeros((4, extent), dtype=dtype, device="npu")
    x[:, 0] = 1
    x[:, -4:] = torch.arange(16, dtype=torch.float32, device=x.device).reshape(4, 4).to(dtype)
    scheduled = single(model, (x,))
    width = 2 if dtype == torch.float32 or extent == 16386 else 4
    assert int(scheduled.attrs["tl.graph_vector_width"]) == width
    kernel = compile_kernel(scheduled, target)
    torch.testing.assert_close(kernel(x), model(x), rtol=0, atol=0)


def test_injective_producer_chain_has_no_global_intermediate():
    scheduled = _injective((7, 65), broadcast=True, schedule=Schedule(cores=2, threads=64))
    VFChecker()(tvm.IRModule.from_expr(scheduled))
    assert sum(b.name_hint == "SIMT_VF" for b in nodes(scheduled, tirx.SBlock)) == 1
    assert len(scheduled.params) == 3
    stores = [s for s in nodes(scheduled, tirx.BufferStore) if s.buffer.scope() == "global"]
    assert len(stores) == 1
    assert stores[0].buffer.data.same_as(scheduled.buffer_map[scheduled.params[-1]].data)


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: x.add_(1),
        lambda x: torch.sin(x),
        lambda x: x[1:] + 2,
        lambda x: x[:3] + x[2:],
    ],
)
def test_unproven_maps_are_not_legalized(fn):
    with pytest.raises(UnsupportedGraphError):
        single(fn, (torch.empty(16, device="meta"),))


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("transpose_rhs", [False, True])
def test_transposed_output_buffer_uses_physical_coordinates(target, transpose_rhs):
    shape = (12, 5)
    left = Value("input", Spec(shape, "float32", transpose=True))
    right = Value("input", Spec(shape, "float32", transpose=transpose_rhs))
    result = Value("add", left.spec, (left, right))
    output = Value("relu", left.spec, (result,))
    group = Group((left, right), (result, output), (output,))
    program = emit(group, Schedule())
    run = compile_kernel(program, target)
    x = torch.arange(-25, 35, dtype=torch.float32, device="npu").view(5, 12).t()
    physical_y = torch.arange(60, dtype=torch.float32, device="npu").remainder(13).view(shape[::-1] if transpose_rhs else shape)
    y = physical_y.t() if transpose_rhs else physical_y
    raw = run(x.t(), physical_y)
    assert raw.is_contiguous() and raw.shape == shape[::-1]
    torch.testing.assert_close(raw.t(), torch.relu(x + y))


def _schedule_low_precision_rounding(dtype):
    x = torch.empty(65, dtype=getattr(torch, dtype), device="meta")
    return single(lambda x, y: (x + y) - x, (x, x))


def _unary_intrinsic(dtype, operation):
    x = torch.empty(65, dtype=getattr(torch, dtype), device="meta")
    return single(lambda x: getattr(torch, operation)(x), (x,))


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_injective_schedule_preserves_low_precision_operation_boundaries(dtype):
    scheduled = _schedule_low_precision_rounding(dtype)
    casts = nodes(scheduled, tirx.Cast)
    assert sum(str(c.dtype) == dtype for c in casts) >= 2
    assert any(str(c.dtype) == "float32" for c in casts)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("operation", ["exp", "sqrt", "rsqrt"])
@pytest.mark.parametrize("target", TARGETS)
def test_injective_schedule_unary_intrinsic_codegen(dtype, operation, target):
    code = source(_unary_intrinsic(dtype, operation), target)
    assert ("exp" if operation == "exp" else "sqrt") in code
    assert ("with pto.simt(" if target == "pto" else "__simt_vf__") in code


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("target", TARGETS)
def test_injective_schedule_source_codegen(dtype, target):
    kernel = _injective((7, 65), dtype, broadcast=True, cast=True)
    code = source(kernel, target)
    assert ("with pto.simt(" if target == "pto" else "__simt_vf__") in code
    assert ('kernel_kind="vector"' if target == "pto" else "__vector__") in code


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("target", TARGETS)
def test_injective_schedule_vectorizes_aligned_transfers(dtype, target):
    kernel = _injective((64, 128), dtype, broadcast=True)
    assert int(kernel.attrs["tl.graph_vector_width"]) == 4
    code = source(kernel, target)
    expected = "contiguous=4" if target == "pto" else ("__gm__ float4*" if dtype == "float32" else "__gm__ uint2*")
    assert code.count(expected) >= 3


def test_scalar_access_for_misaligned_rows_or_explicit_scalar_request():
    assert _launch(_injective((8, 65), broadcast=True))[2] == 1
    assert _launch(_injective((64, 128), schedule=Schedule(width=1)))[2] == 1


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize(
    "shape,dtype,broadcast,cast",
    [
        ((1,), "float32", False, False),
        ((65,), "float16", False, True),
        ((7, 65), "float32", True, False),
        ((65536,), "bfloat16", False, False),
    ],
)
def test_injective_schedule_runtime(shape, dtype, broadcast, cast, target):
    scheduled = _injective(shape, dtype, broadcast=broadcast, cast=cast)
    kernel = compile_kernel(scheduled, target)
    x = torch.randn(shape, device="npu", dtype=getattr(torch, dtype))
    y = torch.randn((shape[-1],) if broadcast else shape, device="npu", dtype=getattr(torch, dtype))
    expected = torch.relu(x + y)
    if cast:
        expected = expected.float()
    actual = kernel(x, y)

    torch.testing.assert_close(actual, expected)


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_injective_schedule_runtime_nan_and_infinity(dtype, target):
    kernel = compile_kernel(_injective((7,), dtype), target)
    x = torch.tensor([float("nan"), float("inf"), -float("inf"), -1.0, -0.0, 0.0, 1.0], device="npu", dtype=getattr(torch, dtype))
    y = torch.zeros_like(x)
    actual = kernel(x, y)
    expected = torch.relu(x + y)

    torch.testing.assert_close(actual, expected, equal_nan=True)


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_injective_schedule_runtime_low_precision_rounding(dtype, target):
    kernel = compile_kernel(_schedule_low_precision_rounding(dtype), target)
    x_value = torch.ones((65,), device="npu", dtype=getattr(torch, dtype))
    y_value = torch.full_like(x_value, torch.finfo(getattr(torch, dtype)).eps / 2)

    actual = kernel(x_value, y_value)
    expected = (x_value + y_value) - x_value
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("operation", ["exp", "sqrt", "rsqrt"])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_injective_schedule_runtime_unary_intrinsic(dtype, operation, target):
    scheduled = _unary_intrinsic(dtype, operation)
    kernel = compile_kernel(scheduled, target)
    value = torch.linspace(0.25, 2, 65, dtype=getattr(torch, dtype), device="npu")
    value[:6] = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), -1.0, float("nan")], dtype=value.dtype, device=value.device)

    actual = kernel(value)
    expected = getattr(torch, operation)(value)
    torch.testing.assert_close(actual, expected, equal_nan=True)
    zeros = (actual == 0) & (expected == 0)
    assert torch.equal(torch.signbit(actual)[zeros], torch.signbit(expected)[zeros])


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("value_copies", [1, 4])
def test_broadcast_over_disjoint_axes(target, value_copies):
    gates = torch.empty((3, 4, 1), device="meta")
    values = torch.empty((3, value_copies, 5120), device="meta")
    scheduled = single(lambda g, x: g * x, (gates, values))
    assert int(scheduled.attrs["tl.graph_vector_width"]) == 4
    assert ("with pto.simt(" if target == "pto" else "__simt_vf__") in source(scheduled, target)
