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


def normalize(squares, x, weight):
    return (weight.float() * (x * row_scale(squares))).to(torch.bfloat16)


def scaled_row(squares, first, second):
    scale = torch.rsqrt(squares.mean(-1) + 1e-20)
    return (second * (scale * first)) * 0.125


def product_sum(w1, w2, x, y):
    return ((x * (w1.float() * w2.float())) * y).sum(-1)


def weighted_sum(numerator, denominator, values):
    return (values * (numerator / denominator)).sum(dim=1, keepdim=True)


_FP, _BF = torch.float32, torch.bfloat16
_ROW = ((2, 7, 64), _FP)
_HEAD = ((2, 7, 4, 64), _FP)
_STAT = ((2, 7, 4), _FP)
_HEAD_WEIGHT = ((4, 64), _BF)
_MIDDLE = ((2, 2, 64), _FP)
_CASES = pytest.mark.parametrize(
    "model,spec,rule",
    [
        pytest.param(lambda x, w: (w * x.float()).sum(1), [((2, 3, 193), _BF), ((2, 3, 1), _FP)],
                     "fused_middle_axis_weighted_sum", id="broadcast-weight-first"),
        pytest.param(lambda x, w: (x.float() * w).sum(1), [((3, 4, 259), _BF), ((3, 4, 1), _FP)],
                     "fused_middle_axis_weighted_sum", id="broadcast-weight"),
        pytest.param(lambda x, w: (x * w).sum(1, keepdim=True), [((2, 5, 64), _FP), ((2, 5, 1), _FP)],
                     "fused_middle_axis_weighted_sum", id="broadcast-weight-keepdim"),
        pytest.param(row_scale, [((2, 7, 256), _FP)], "fused_last_axis_rsqrt", id="row-scale"),
        pytest.param(normalize, [_ROW, _ROW, ((64,), _BF)], "fused_last_axis_rmsnorm", id="bfloat16-weight"),
        pytest.param(normalize, [((9, 32), _FP), ((9, 32), _FP), ((32,), _FP)], "fused_last_axis_rmsnorm", id="float-weight"),
        pytest.param(normalize, [((1, 65), _FP), ((1, 65), _FP), ((65,), _BF)], "fused_last_axis_rmsnorm", id="single-row-odd-width"),
        pytest.param(scaled_row, [_HEAD, _STAT, _STAT], "fused_last_axis_scaled_rsqrt", id="scaled-row"),
        pytest.param(product_sum, [_HEAD_WEIGHT, _HEAD_WEIGHT, _HEAD, _HEAD], "fused_last_axis_product_sum", id="product-sum"),
        pytest.param(weighted_sum, [_MIDDLE, ((2, 1, 64), _FP), _MIDDLE], "fused_middle_axis_weighted_sum", id="weighted-sum"),
        pytest.param(
            weighted_sum, [((1, 3, 5), _FP), ((1, 1, 5), _FP), ((1, 3, 5), _FP)],
            "fused_middle_axis_weighted_sum", id="weighted-sum-odd-axis",
        ),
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


def _misindexed_weight():
    squares = te.placeholder((7, 64), dtype="float32")
    x = te.placeholder(squares.shape, dtype="float32")
    weight = te.placeholder((64,), dtype="bfloat16")
    k = te.reduce_axis((0, 64), "k")
    total = te.compute((7, 1), lambda row, _: te.sum(squares[row, k], axis=k))

    def epilogue(row, col):
        scale = tirx.rsqrt(total[row, 0] / 64 + tirx.const(1e-20, "float32"))
        return (weight[0].astype("float32") * (x[row, col] * scale)).astype("bfloat16")

    out = te.compute(squares.shape, epilogue)
    return te.create_prim_func([squares, x, weight, out])


def _misindexed_denominator():
    numerator = te.placeholder((2, 2, 64), dtype="float32")
    denom = te.placeholder((2, 1, 64), dtype="float32")
    values = te.placeholder(numerator.shape, dtype="float32")
    head = te.reduce_axis((0, 2), name="head")
    out = te.compute(
        (2, 1, 64),
        lambda b, _, j: te.sum(values[b, head, j] * (numerator[b, head, j] / denom[0, 0, j]), axis=head),
    )
    return te.create_prim_func([numerator, denom, values, out])


def _misindexed_row_weight():
    values = te.placeholder((3, 5, 64), dtype="float32")
    weights = te.placeholder((3, 5, 1), dtype="float32")
    k = te.reduce_axis((0, 5), name="k")
    out = te.compute((3, 64), lambda b, j: te.sum(values[b, k, j] * weights[0, k, 0], axis=k))
    return te.create_prim_func([values, weights, out])


def _misindexed_product():
    x = te.placeholder((2, 7, 4, 64), dtype="float32")
    y = te.placeholder(x.shape, dtype="float32")
    w1 = te.placeholder((4, 64), dtype="bfloat16")
    w2 = te.placeholder(w1.shape, dtype="bfloat16")
    k = te.reduce_axis((0, 64), name="k")

    def reduce(b, s, h):
        weights = w1[0, k].astype("float32") * w2[h, k].astype("float32")
        return te.sum((x[b, s, h, k] * weights) * y[b, s, h, k], axis=k)

    out = te.compute((2, 7, 4), reduce)
    return te.create_prim_func([w1, w2, x, y, out])


@pytest.mark.parametrize("make_program", [_misindexed_weight, _misindexed_denominator, _misindexed_product, _misindexed_row_weight])
def test_fused_reduction_rejects_wrong_broadcast_indices(make_program):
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
    if model in (row_scale, scaled_row, normalize):
        # The squared-values buffer is a real input. It can differ from x*x.
        inputs[0].abs_()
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
    inputs = [x.to("npu") for x in inputs]

    def compare():
        actual = runner(*inputs).cpu()
        expected = model(*inputs).cpu()
        rtol = 1.6e-2 if expected.dtype == torch.bfloat16 else 1.0e-4
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=1e-5, equal_nan=True)

    compare()
    if model is normalize:
        # The warmed executable must read the current affine weights each call.
        inputs[2].neg_().add_(0.5)
        compare()


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target,execution_backend", _BACKENDS)
def test_broadcast_weighted_sum_rounds_products_before_cancellation(target, execution_backend):
    def weighted(x, w):
        return (x * w).sum(1)

    mod, _ = _candidate(weighted, [_MIDDLE, ((2, 2, 1), _FP)])
    runner = build_runner(mod, GraphConfig(target=target, execution_backend=execution_backend))
    x = torch.zeros(2, 2, 64, device="npu")
    w = torch.full((2, 2, 1), 127.984375, device="npu")
    torch.testing.assert_close(runner(x, w), weighted(x, w))
    # The first pair cancels after rounding. The second overflows to +inf and -inf.
    x[0, 0], x[0, 1] = 128.015625, -128.015625
    x[1, 0], x[1, 1] = 1e38, -1e38
    torch.testing.assert_close(runner(x, w), weighted(x, w), rtol=0, atol=0, equal_nan=True)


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
    assert scheduled.attrs["tl.graph_schedule"] == "fused_middle_axis_weighted_sum"
    kernel = _compile(scheduled, target, execution_backend)
    generator = torch.Generator().manual_seed(108)
    inputs = [torch.randn(shape, generator=generator).to("npu") for shape, _ in spec]
    inputs[1].abs_().add_(0.25)
    actual = kernel(*(inputs[call_order[i]] for i in order))
    torch.testing.assert_close(actual.cpu(), weighted_sum(*inputs).cpu(), rtol=1e-4, atol=1e-5)
