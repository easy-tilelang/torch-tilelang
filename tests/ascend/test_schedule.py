"""Scalar graph TIR must acquire Ascend ownership and preserve VF boundaries."""

from types import SimpleNamespace

import pytest
import torch

import tilelang.testing
from tilelang import tvm
from tilelang.ascend.analysis import VFChecker
from torch_tilelang.schedules.ascend import schedule_primfunc
from torch_tilelang.schedules.ascend.elementwise import ElementwiseScheduleError, legalize_scalar_arithmetic, schedule_elementwise
from torch_tilelang import GraphConfig
from torch_tilelang.compat.tilelang import lower_for_source
from torch_tilelang.config import _DeviceConfig, _ScheduleConfig
from tvm import te, tirx

from tests.ascend._targets import TARGETS, compile_kernel, runtime_targets


def _injective(shape, dtype="float32", *, broadcast=False, cast=False):
    x = te.placeholder(shape, dtype, name="x")
    y = te.placeholder((shape[-1],) if broadcast else shape, dtype, name="y")
    added = te.compute(shape, lambda *indices: x[indices] + y[indices[-1] if broadcast else indices], name="added")
    result_dtype = "float32" if cast else dtype
    result = te.compute(
        shape,
        lambda *indices: tirx.Cast(result_dtype, te.max(added[indices], tirx.const(0, dtype))),
        name="result",
    )
    return te.create_prim_func([x, y, result]).with_attr("global_symbol", "main")


def _collect(body, cls):
    nodes = []
    tirx.stmt_functor.post_order_visit(body, lambda node: nodes.append(node) if isinstance(node, cls) else None)
    return nodes


def _launch(scheduled):
    extents = {node.node.thread_tag: int(node.value) for node in _collect(scheduled.body, tirx.AttrStmt)
               if node.attr_key == "thread_extent"}
    return extents["blockIdx.x"], extents["threadIdx.x"], int(scheduled.attrs["tl.graph_vector_width"])


@pytest.mark.parametrize("size,expected", [
    (196, (4, 64, 1)),  # One thread per element, with a partial last group.
    (512, (8, 64, 1)),
    (516, (5, 128, 1)),
    (1032, (5, 256, 1)),
    (2052, (3, 256, 4)),  # More arithmetic than a single device pass can cover.
])
def test_small_arithmetic_chains_use_independent_threads(size, expected):
    source = te.placeholder((size,), "float32", name="source")
    value = source
    for index in range(4):
        value = te.compute((size,), lambda i: value[i] * 0.75 + 1, name=f"stage_{index}")
    func = te.create_prim_func([source, value])
    config = _DeviceConfig(vector_cores=8)
    alternatives = []
    assert _launch(schedule_elementwise(func, config, alternatives=alternatives)) == expected
    if size > 8 * 256:
        alternate, = alternatives
        assert _launch(schedule_elementwise(func, alternate)) == (8, 256, 1)
    else:
        assert not alternatives
    # Explicit launch choices still take priority in controlled comparisons.
    fixed = _ScheduleConfig(tile_size=512, threads=128, num_cores=3)
    assert _launch(schedule_elementwise(func, fixed)) == (min(3, (size + 511) // 512), 128, 4)


def test_elementwise_schedule_respects_device_capacity_and_balances_full_tiles():
    config = _DeviceConfig(vector_cores=12)
    for rows, grid in ((2, 1), (64, 8), (176, 11), (223, 12), (256, 12), (272, 12)):
        # For 32 full tiles, eight groups would take four trips instead of three.
        alternatives = []
        func = _injective((rows, 128), "bfloat16", broadcast=True)
        program = schedule_elementwise(func, config, alternatives=alternatives)
        assert _launch(program) == (grid, 128 if rows == 2 else 256, 4)
        if rows == 256:
            balanced, = alternatives
            assert _launch(schedule_elementwise(func, balanced)) == (8, 256, 4)
        else:
            assert not alternatives


def test_offline_schedule_alternative_uses_default_target(monkeypatch):
    monkeypatch.setenv("TILELANG_DEFAULT_TARGET", "pto")
    func = _injective((33, 1024))
    alternatives = []
    schedule_primfunc(func, alternatives=alternatives)
    alternate, = alternatives
    assert alternate.target == "pto"
    assert _launch(schedule_primfunc(func, alternate)) == (11, 256, 4)


@pytest.mark.parametrize("cores", [8, 16, 32])
@pytest.mark.parametrize("tail", [1, 4, 256])
def test_heavy_expression_keeps_scalar_coverage_across_waves(cores, tail):
    n = cores * 256 + tail
    x = te.placeholder((n,), "float32")
    value = x
    for index in range(8):
        value = te.compute((n,), lambda i: value[i] * 0.75 + 1, name=f"stage_{index}")
    func = te.create_prim_func([x, value])
    alternatives = []
    main = schedule_elementwise(func, _DeviceConfig(vector_cores=cores), alternatives=alternatives)
    assert _launch(main) == (cores, 256, 1)
    other, = alternatives
    extra = []
    assert _launch(schedule_elementwise(func, other, alternatives=extra)) == (cores // 4 + 1, 256, 4 if n % 4 == 0 else 1)
    assert not extra


def test_injective_producer_chain_has_no_gm_intermediate():
    original = _injective((7, 65), broadcast=True)
    scheduled = schedule_elementwise(original, SimpleNamespace(tile_size=192, threads=64, num_cores=2))

    module = tvm.IRModule.from_expr(scheduled)
    VFChecker()(module)
    vfs = [block for block in _collect(scheduled.body, tirx.SBlock) if block.name_hint == "SIMT_VF"]
    assert len(vfs) == 1
    stores = _collect(scheduled.body, tirx.BufferStore)
    assert len(stores) == 1
    assert stores[0].buffer.same_as(scheduled.buffer_map[scheduled.params[-1]])
    input_buffers = {scheduled.buffer_map[param] for param in scheduled.params[:-1]}
    assert all(load.buffer in input_buffers for load in _collect(scheduled.body, tirx.BufferLoad))
    assert not any(block.alloc_buffers for block in _collect(scheduled.body, tirx.SBlock))
    thread_tags = [node.node.thread_tag for node in _collect(scheduled.body, tirx.AttrStmt) if node.attr_key == "thread_extent"]
    assert thread_tags.count("blockIdx.x") == 1
    assert thread_tags.count("threadIdx.x") == 1


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("transpose_rhs", [False, True])
def test_transposed_output_buffer_uses_physical_coordinates(target, transpose_rhs):
    from torch_tilelang.layout import TIR_TRANSPOSE_ATTR

    # This explicit TIR contract requests a column-major logical output.
    shape = (12, 5)
    transposed = (0, 1, 2) if transpose_rhs else (0, 2)
    func = _injective(shape).with_attr(TIR_TRANSPOSE_ATTR, transposed)
    program = schedule_elementwise(func)
    assert int(program.attrs["tl.graph_vector_width"]) == (4 if transpose_rhs else 1)
    run = compile_kernel(program, target)
    x = torch.arange(-25, 35, dtype=torch.float32, device="npu").view(5, 12).t()
    physical_y = torch.arange(60, dtype=torch.float32, device="npu").remainder(13).view(shape[::-1] if transpose_rhs else shape)
    y = physical_y.t() if transpose_rhs else physical_y
    raw = run(x.t(), physical_y)
    assert raw.is_contiguous() and raw.shape == shape[::-1]
    torch.testing.assert_close(raw.t(), torch.relu(x + y))


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("target", TARGETS)
def test_injective_schedule_source_codegen(dtype, target):
    scheduled = schedule_elementwise(_injective((7, 65), dtype, broadcast=True, cast=True))
    artifact = lower_for_source(scheduled, GraphConfig(target=target))

    if target == "pto":
        assert "with pto.simt(" in artifact.kernel_source
        assert 'kernel_kind="vector"' in artifact.kernel_source
    else:
        assert "__simt_vf__" in artifact.kernel_source
        assert "__vector__" in artifact.kernel_source
        assert "asc_vf_call" in artifact.kernel_source


def test_injective_schedule_rejects_out_of_bounds_read():
    x = te.placeholder((8,), "float32", name="x")
    output = te.compute((8,), lambda i: x[i + 1], name="output")
    function = te.create_prim_func([x, output])

    with pytest.raises(ElementwiseScheduleError, match="input read"):
        schedule_elementwise(function)


def test_injective_schedule_rejects_input_mutation():
    x = te.placeholder((8,), "float32", name="x")
    intermediate = te.compute((8,), lambda i: x[i] + 1, name="intermediate")
    output = te.compute((8,), lambda i: intermediate[i] * 2, name="output")
    function = te.create_prim_func([x, intermediate, output])

    with pytest.raises(ElementwiseScheduleError, match="Input mutation"):
        schedule_elementwise(function)


def test_injective_schedule_rejects_partial_output_domain():
    function = _injective((65,))

    def shorten(node):
        if isinstance(node, tirx.For):
            return tirx.For(node.loop_var, node.min, 32, node.kind, node.body)
        return None

    partial = function.with_body(tirx.stmt_functor.ir_transform(function.body, None, shorten))
    with pytest.raises(ElementwiseScheduleError, match="part of its spatial domain"):
        schedule_elementwise(partial)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_injective_schedule_preserves_low_precision_operation_boundaries(dtype):
    x = te.placeholder((65,), dtype, name="x")
    y = te.placeholder((65,), dtype, name="y")
    summed = te.compute((65,), lambda i: x[i] + y[i], name="summed")
    output = te.compute((65,), lambda i: summed[i] - x[i], name="output")
    scheduled = schedule_elementwise(te.create_prim_func([x, y, output]).with_attr("global_symbol", "main"))
    store = _collect(scheduled.body, tirx.BufferStore)[0]

    assert isinstance(store.value, tirx.Cast)
    assert str(store.value.dtype) == dtype
    assert isinstance(store.value.value, tirx.Sub)
    assert str(store.value.value.dtype) == "float32"
    assert any(str(cast.dtype) == dtype and isinstance(cast.value, tirx.Add) for cast in _collect(store.value, tirx.Cast))


def _unary_intrinsic(dtype, operation):
    source = te.placeholder((65,), dtype, name="source")
    output = te.compute((65,), lambda i: getattr(tirx, operation)(source[i]), name="output")
    return te.create_prim_func([source, output]).with_attr("global_symbol", "main")


@pytest.mark.parametrize("operation", ["exp", "sqrt", "rsqrt"])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("target", TARGETS)
def test_injective_schedule_unary_intrinsic_codegen(dtype, operation, target):
    scheduled = schedule_elementwise(_unary_intrinsic(dtype, operation))
    artifact = lower_for_source(scheduled, GraphConfig(target=target))
    assert ("with pto.simt(" if target == "pto" else "__simt_vf__") in artifact.kernel_source
    calls = _collect(scheduled.body, tirx.Call)
    arithmetic = [call for call in calls if call.op.same_as(tvm.ir.Op.get(f"tirx.{operation}"))]
    assert len(arithmetic) == 1
    assert str(arithmetic[0].dtype) == "float32"
    if dtype != "float32":
        store = _collect(scheduled.body, tirx.BufferStore)[0]
        assert isinstance(store.value, tirx.Cast)
        assert str(store.value.dtype) == dtype


def test_injective_schedule_rejects_non_whitelisted_call():
    with pytest.raises(ElementwiseScheduleError, match="Only unary floating"):
        schedule_elementwise(_unary_intrinsic("float32", "log"))


def test_scalar_legalization_preserves_other_call_arguments_and_annotations():
    condition = tirx.Var("condition", "bool")
    value = tirx.Var("value", "bfloat16")
    expression = tirx.Call(
        "bfloat16",
        tvm.ir.Op.get("tirx.if_then_else"),
        [condition, value + value, value],
        annotations={"graph_test": tirx.const(1, "int32")},
    )
    legalized = legalize_scalar_arithmetic(expression)

    assert isinstance(legalized, tirx.Call)
    assert legalized.op.same_as(expression.op)
    assert legalized.args[0].same_as(condition)
    assert int(legalized.annotations["graph_test"]) == 1
    assert isinstance(legalized.args[1], tirx.Cast)
    assert str(legalized.args[1].dtype) == "bfloat16"


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("target", TARGETS)
def test_injective_schedule_vectorizes_aligned_gm_transfers(dtype, target):
    scheduled = schedule_elementwise(_injective((64, 128), dtype, broadcast=True))
    assert int(scheduled.attrs["tl.graph_vector_width"]) == 4
    artifact = lower_for_source(scheduled, GraphConfig(target=target))

    # The current Ascend target caps transfers at 64 bits: chunks of four
    # float32 values become two float2 transfers. The scalar NaN-preserving
    # expression stays between those loads and stores in thread-local arrays.
    if target == "pto":
        assert "pto.alloc_buffer((4,)" in artifact.kernel_source
        assert f"contiguous={2 if dtype == 'float32' else 4}" in artifact.kernel_source
    else:
        vector_type = "float2" if dtype == "float32" else "uint2"
        assert f"__gm__ {vector_type}*" in artifact.kernel_source
    assert "output_chunk" in artifact.kernel_source


def test_injective_schedule_keeps_non_aligned_rows_scalar():
    scheduled = schedule_elementwise(_injective((7, 65), broadcast=True))
    assert int(scheduled.attrs["tl.graph_vector_width"]) == 1
    forced_scalar = schedule_elementwise(_injective((64, 128)), SimpleNamespace(vector_width=1))
    assert int(forced_scalar.attrs["tl.graph_vector_width"]) == 1


@pytest.mark.parametrize(
    "shape,config",
    [
        (((1 << 31) * 1024,), SimpleNamespace(tile_size=1024)),
        ((128,), SimpleNamespace(tile_size=(1 << 31) - 1)),
    ],
)
def test_injective_schedule_rejects_index_overflow_without_allocating(shape, config):
    source = te.placeholder(shape, "float32", name="source")
    output = te.compute(shape, lambda *indices: source[indices] + 1, name="output")
    function = te.create_prim_func([source, output])

    with pytest.raises(ElementwiseScheduleError, match="int32 indexing range"):
        schedule_elementwise(function, config)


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
    scheduled = schedule_elementwise(_injective(shape, dtype, broadcast=broadcast, cast=cast))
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
    kernel = compile_kernel(schedule_elementwise(_injective((7,), dtype)), target)
    x = torch.tensor([float("nan"), float("inf"), -float("inf"), -1.0, -0.0, 0.0, 1.0], device="npu", dtype=getattr(torch, dtype))
    y = torch.zeros_like(x)
    actual = kernel(x, y)
    expected = torch.relu(x + y)

    torch.testing.assert_close(actual, expected, equal_nan=True)


@tilelang.testing.requires_ascend
@runtime_targets
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_injective_schedule_runtime_low_precision_rounding(dtype, target):
    x = te.placeholder((65,), dtype, name="x")
    y = te.placeholder((65,), dtype, name="y")
    summed = te.compute((65,), lambda i: x[i] + y[i], name="summed")
    output = te.compute((65,), lambda i: summed[i] - x[i], name="output")
    scheduled = schedule_elementwise(te.create_prim_func([x, y, output]).with_attr("global_symbol", "main"))
    kernel = compile_kernel(scheduled, target)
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
    scheduled = schedule_elementwise(_unary_intrinsic(dtype, operation))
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
def test_grouped_decode_gate_broadcast_source(target, value_copies):
    # In a three-token verification step a different gate scales each of four
    # hidden-state copies. Values can be shared across copies or per-copy.
    gates = te.placeholder((3, 4, 1), "float32", name="gates")
    values = te.placeholder((3, value_copies, 5120), "float32", name="values")
    output = te.compute(
        (3, 4, 5120),
        lambda token, copy, col: gates[token, copy, 0] * values[token, 0 if value_copies == 1 else copy, col],
        name="output",
    )
    # The Relax frontend uses int64 index expressions for this model.
    func = te.create_prim_func([gates, values, output], index_dtype_override="int64").with_attr("global_symbol", "main")
    scheduled = schedule_elementwise(func)
    assert int(scheduled.attrs["tl.graph_vector_width"]) == 4
    source = lower_for_source(scheduled, GraphConfig(target=target)).kernel_source
    assert ("with pto.simt(" if target == "pto" else "__simt_vf__") in source
