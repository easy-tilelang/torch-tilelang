"""Exercise the graph-generated reductions used by the fused Ascend schedules."""

import pytest
import tilelang.testing
import torch
from torch_tilelang import GraphConfig, fx_to_relax
from torch_tilelang.compat.tilelang import lower_for_source
from torch_tilelang.fusion import kernel_count, make_fusion_candidate
from torch_tilelang.runtime import build_runner
from torch_tilelang.schedules.ascend.schedule import UnsupportedScheduleError, schedule_primfunc
from tvm import te, tirx

from tests._ir import nodes
from tests.ascend.test_operators import _BACKENDS, _TARGETS, _compile


def row_scale(squares):
    return torch.rsqrt(squares.mean(-1, keepdim=True) + 1e-20)


def middle_scale(squares):
    return torch.rsqrt(squares.mean(1, keepdim=True) + 1e-20)


def normalize(squares, x, weight):
    return (weight.float() * (x * row_scale(squares))).to(torch.bfloat16)


def normalize_plain(squares, x):
    return x * row_scale(squares)


def normalize_residual(squares, x, weight, residual):
    return residual + (weight.float() * (x * row_scale(squares))).to(torch.bfloat16)


def scaled_row(squares, first, second):
    scale = torch.rsqrt(squares.mean(-1) + 1e-20)
    return (second * (scale * first)) * 0.125


def product_sum(w1, w2, x, y):
    return ((x * (w1.float() * w2.float())) * y).sum(-1)


def weighted_sum(numerator, denominator, values):
    return (values * (numerator / denominator)).sum(dim=1, keepdim=True)


def column_sum(numerator, denominator, values):
    return (values * (numerator / denominator)).sum(dim=0, keepdim=True)


_FP, _BF, _F16 = torch.float32, torch.bfloat16, torch.float16
_ROW = ((2, 7, 64), _FP)
_WIDE = ((1, 32769), _FP)
_STAT = ((2, 7, 4), _FP)
_HEAD = ((2, 7, 4, 64), _FP)
_HEAD_WEIGHT = ((4, 64), _BF)
_MIDDLE = ((2, 2, 64), _FP)
_COLUMN = ((2, 64), _FP)

# One row per proven property rather than per graph shape: activation dtype,
# optional affine weight, operand count, reduction axis, rank and extent all
# vary independently so a hard-coded pattern shows up as a missing rule.
_CASES = pytest.mark.parametrize(
    "model,spec,rule",
    [
        pytest.param(row_scale, [_ROW], "fused_row_rsqrt", id="row-scale"),
        pytest.param(row_scale, [_WIDE], "fused_row_rsqrt", id="row-scale-chunked"),
        pytest.param(middle_scale, [((2, 7, 4), _FP)], "fused_row_rsqrt", id="middle-axis-scale"),
        pytest.param(normalize, [_ROW, _ROW, ((64,), _BF)], "fused_row_rmsnorm", id="bfloat16-weight"),
        pytest.param(normalize, [_ROW, _ROW, ((64,), _FP)], "fused_row_rmsnorm", id="float-weight"),
        pytest.param(normalize, [_ROW, ((2, 7, 64), _BF), ((64,), _BF)], "fused_row_rmsnorm", id="bfloat16-activation"),
        pytest.param(normalize, [_ROW, ((2, 7, 64), _F16), ((64,), _F16)], "fused_row_rmsnorm", id="float16-activation"),
        pytest.param(normalize, [((1, 65), _FP), ((1, 65), _FP), ((65,), _BF)], "fused_row_rmsnorm", id="single-row-odd-width"),
        pytest.param(normalize_plain, [_ROW, _ROW], "fused_row_rmsnorm", id="no-affine-weight"),
        pytest.param(
            normalize_residual, [_ROW, _ROW, ((64,), _BF), ((2, 7, 64), _BF)], "fused_row_rmsnorm", id="residual-epilogue",
        ),
        pytest.param(scaled_row, [_HEAD, _STAT, _STAT], "fused_row_scaled_rsqrt", id="scaled-row"),
        pytest.param(product_sum, [_HEAD_WEIGHT, _HEAD_WEIGHT, _HEAD, _HEAD], "fused_row_prologue_sum", id="product-sum"),
        pytest.param(product_sum, [((4, 64), _FP), ((4, 64), _FP), _HEAD, _HEAD], "fused_row_prologue_sum", id="float-weight-product"),
        pytest.param(weighted_sum, [_MIDDLE, ((2, 1, 64), _FP), _MIDDLE], "fused_row_prologue_sum", id="weighted-sum"),
        pytest.param(
            weighted_sum, [((1, 3, 5), _FP), ((1, 1, 5), _FP), ((1, 3, 5), _FP)],
            "fused_row_prologue_sum", id="weighted-sum-odd-axis",
        ),
        pytest.param(column_sum, [_COLUMN, ((1, 64), _FP), _COLUMN], "fused_row_prologue_sum", id="singleton-output"),
    ],
)


def _candidate(model, spec):
    inputs = tuple(torch.empty(shape, dtype=dtype, device="meta") for shape, dtype in spec)
    mod = make_fusion_candidate(fx_to_relax(torch.fx.symbolic_trace(model), inputs))
    assert kernel_count(mod) == 1
    (func,) = (f for f in mod.functions.values() if isinstance(f, tirx.PrimFunc))
    return mod, func


@_CASES
@pytest.mark.parametrize("target", _TARGETS)
def test_fused_reduction_codegen(model, spec, rule, target):
    _, func = _candidate(model, spec)
    config = GraphConfig(target=target)
    scheduled = schedule_primfunc(func.with_attr("global_symbol", "reduction"), config)
    assert scheduled.attrs["tl.graph_schedule"] == rule
    assert scheduled.attrs["global_symbol"] == "reduction"
    assert len(scheduled.params) == len(func.params)
    source = lower_for_source(scheduled, config).kernel_source
    assert ("with pto.simt(" if target == "pto" else "asc_vf_call<") in source
    # The relaunched loops stay inside the bounded vector domain even when a
    # reduction extent or a trailing axis exceeds one chunk.
    extents = [int(loop.extent) for loop in nodes(scheduled, tirx.For) if loop.kind == tirx.ForKind.PARALLEL]
    assert extents and max(extents) <= 16384


def _fixed_weight_program():
    """A sum whose weight reads a proven constant batch index."""
    x = te.placeholder((2, 7, 4, 64), dtype="float32")
    y = te.placeholder(x.shape, dtype="float32")
    w1 = te.placeholder((4, 64), dtype="float32")
    w2 = te.placeholder((4, 64), dtype="bfloat16")
    k = te.reduce_axis((0, 64), "k")

    def reduce(batch, row, head):
        weights = w1[0, k] * w2[head, k].astype("float32")
        return te.sum((x[batch, row, head, k] * weights) * y[batch, row, head, k], axis=k)

    return te.create_prim_func([w1, w2, x, y, te.compute((2, 7, 4), reduce)])


def _fixed_denominator_program():
    """A sum whose denominator reads a proven constant batch index."""
    numerator = te.placeholder((2, 2, 64), dtype="float32")
    denominator = te.placeholder((2, 1, 64), dtype="float32")
    values = te.placeholder(numerator.shape, dtype="float32")
    head = te.reduce_axis((0, 2), name="head")
    out = te.compute(
        (2, 1, 64),
        lambda batch, _, column: te.sum(
            values[batch, head, column] * (numerator[batch, head, column] / denominator[0, 0, column]), axis=head
        ),
    )
    return te.create_prim_func([numerator, denominator, values, out])


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
@pytest.mark.parametrize(
    "make_program,reference",
    [
        pytest.param(
            _fixed_weight_program,
            lambda w1, w2, x, y: ((x * (w1[0] * w2.float())) * y).sum(-1),
            id="constant-weight-index",
        ),
        pytest.param(
            _fixed_denominator_program,
            lambda numerator, denominator, values: (values * (numerator / denominator[0])).sum(dim=1, keepdim=True),
            id="constant-denominator-index",
        ),
    ],
)
def test_prologue_reissues_proven_indices(make_program, reference, target, execution_backend):
    # The term is re-emitted, not re-authored, so a proven constant index must
    # survive the flat relaunch instead of being rejected or "corrected".
    scheduled = schedule_primfunc(make_program())
    assert scheduled.attrs["tl.graph_schedule"] == "fused_row_prologue_sum"
    kernel = _compile(scheduled, target, execution_backend)
    generator = torch.Generator().manual_seed(29)
    inputs = []
    for param in scheduled.params[:-1]:
        buffer = scheduled.buffer_map[param]
        shape = tuple(int(extent) for extent in buffer.shape)
        dtype = torch.bfloat16 if str(buffer.dtype) == "bfloat16" else torch.float32
        inputs.append(torch.randn(shape, generator=generator).to(dtype))
    expected = reference(*inputs)
    actual = kernel(*[value.to("npu") for value in inputs])
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-5)


def _misindexed_weight():
    squares = te.placeholder((7, 64), dtype="float32")
    x = te.placeholder(squares.shape, dtype="float32")
    weight = te.placeholder((64,), dtype="bfloat16")
    k = te.reduce_axis((0, 64), "k")
    total = te.compute((7, 1), lambda row, _: te.sum(squares[row, k], axis=k))

    def epilogue(row, column):
        scale = tirx.rsqrt(total[row, 0] / 64 + tirx.const(1e-20, "float32"))
        return (weight[0].astype("float32") * (x[row, column] * scale)).astype("bfloat16")

    return te.create_prim_func([squares, x, weight, te.compute(squares.shape, epilogue)])


def _max_product():
    x = te.placeholder((2, 7, 4, 64), dtype="float32")
    y = te.placeholder(x.shape, dtype="float32")
    w1 = te.placeholder((4, 64), dtype="bfloat16")
    w2 = te.placeholder(w1.shape, dtype="bfloat16")
    k = te.reduce_axis((0, 64), name="k")

    def reduce(batch, row, head):
        weights = w1[head, k].astype("float32") * w2[head, k].astype("float32")
        return te.max((x[batch, row, head, k] * weights) * y[batch, row, head, k], axis=k)

    return te.create_prim_func([w1, w2, x, y, te.compute((2, 7, 4), reduce)])


@pytest.mark.parametrize("make_program", [_misindexed_weight, _max_product])
def test_fused_reduction_rejects_unproven_reads(make_program):
    # A shortened operand read and a non-sum update both stay on the baseline.
    with pytest.raises(UnsupportedScheduleError):
        schedule_primfunc(make_program())


@pytest.mark.parametrize(
    "model,spec",
    [(product_sum, [_HEAD_WEIGHT, _HEAD_WEIGHT, _HEAD, _HEAD]), (weighted_sum, [_MIDDLE, ((2, 1, 64), _FP), _MIDDLE])],
)
def test_fused_reduction_rejects_predicated_intermediate(model, spec):
    _, func = _candidate(model, spec)
    external = set(func.buffer_map.values())
    producer = next(store for store in nodes(func, tirx.BufferStore) if store.buffer not in external)

    # An inlined producer can lose its store predicate. Verify it before
    # relying on the normalized reduction expression for graph dispatch.
    def predicate_store(node):
        if node.same_as(producer):
            return tirx.BufferStore(node.buffer, node.value, node.indices, tirx.const(False, "bool"))

    body = tirx.stmt_functor.ir_transform(func.body, None, predicate_store, ["tirx.BufferStore"])
    with pytest.raises(UnsupportedScheduleError):
        schedule_primfunc(func.with_body(body))


def test_row_scale_rejects_negative_zero_initializer():
    _, func = _candidate(row_scale, [_ROW])
    initial = next(block.init for block in nodes(func, tirx.SBlock) if block.init is not None)

    def negative_zero(node):
        if node.same_as(initial):
            return tirx.BufferStore(node.buffer, tirx.FloatImm("float32", -0.0), node.indices)

    body = tirx.stmt_functor.ir_transform(func.body, None, negative_zero, ["tirx.BufferStore"])
    with pytest.raises(UnsupportedScheduleError):
        schedule_primfunc(func.with_body(body))


@tilelang.testing.requires_ascend
@_CASES
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
def test_fused_reduction_executes_on_ascend(model, spec, rule, target, execution_backend):
    mod, _ = _candidate(model, spec)
    runner = build_runner(mod, GraphConfig(target=target, execution_backend=execution_backend))
    (kernel,) = runner.kernels.values()
    assert kernel.prim_func.attrs["tl.graph_schedule"] == rule
    assert kernel.execution_backend == execution_backend

    generator = torch.Generator().manual_seed(41)
    inputs = [torch.randn(shape, generator=generator).to(dtype) for shape, dtype in spec]
    if model in (row_scale, middle_scale, scaled_row, normalize, normalize_plain, normalize_residual):
        # The squared-values buffer is a real input. It can differ from x*x.
        inputs[0].abs_()
    if model in (row_scale, scaled_row, normalize, normalize_plain, normalize_residual):
        rows = inputs[0].reshape(-1, inputs[0].size(-1))
        if len(rows) >= 4:
            rows[0].zero_()
            rows[1].fill_(2.0**-24)
            rows[2, -1] = float("nan")
            rows[3, -1] = float("inf")
    if model is weighted_sum:
        inputs[1].abs_().add_(0.25)
        inputs[1][0, 0, 0] = 0
        inputs[0][0, :, 0] = 0  # 0/0 must propagate across the reduction.
    if model is column_sum:
        inputs[1].abs_().add_(0.25)
        inputs[1].view(-1)[0] = 0
        inputs[0][:, 0] = 0  # 0/0 must propagate across the reduction.
    inputs = [x.to("npu") for x in inputs]

    def compare():
        actual = runner(*inputs).cpu()
        expected = model(*inputs).cpu()
        rtol = {torch.bfloat16: 1.6e-2, torch.float16: 1.0e-2}.get(expected.dtype, 1.0e-4)
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=1e-5, equal_nan=True)

    compare()
    if model is normalize:
        # The warmed executable must read the current affine weights each call.
        inputs[2].neg_().add_(0.5)
        compare()


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
def test_weighted_sum_preserves_reordered_input_abi(target, execution_backend):
    spec = [_MIDDLE, ((2, 1, 64), _FP), _MIDDLE]
    mod, func = _candidate(weighted_sum, spec)
    main = mod["main"]
    (binding,) = main.body.blocks[0].bindings
    graph_inputs = {param: i for i, param in enumerate(main.params)}
    call_order = [graph_inputs[var] for var in binding.value.args[1].fields]

    # Change only the function's argument order. The denominator and the two
    # tensors of identical shape must retain their original meaning.
    order = [2, 0, 1]
    reordered = tirx.PrimFunc(
        [*(func.params[i] for i in order), func.params[-1]], func.body, func.ret_type, func.buffer_map, func.attrs
    )
    scheduled = schedule_primfunc(reordered, GraphConfig(target=target))
    assert scheduled.attrs["tl.graph_schedule"] == "fused_row_prologue_sum"
    kernel = _compile(scheduled, target, execution_backend)
    generator = torch.Generator().manual_seed(108)
    inputs = [torch.randn(shape, generator=generator).to("npu") for shape, _ in spec]
    inputs[1].abs_().add_(0.25)
    actual = kernel(*(inputs[call_order[i]] for i in order))
    torch.testing.assert_close(actual.cpu(), weighted_sum(*inputs).cpu(), rtol=1e-4, atol=1e-5)
