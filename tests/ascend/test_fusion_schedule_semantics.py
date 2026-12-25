"""A specialized schedule must account for the entire fused computation."""

import pytest
import torch

import tilelang.testing
from torch_tilelang import fx_to_relax
from torch_tilelang.fusion import kernel_count, make_fusion_candidate
from torch_tilelang.layout import KERNEL_ALIGNMENT_ATTR, TIR_TRANSPOSE_ATTR
from torch_tilelang.ops.indexing import gather, indexed_dot
from torch_tilelang.schedules.ascend import UnsupportedScheduleError, schedule_primfunc
from torch_tilelang.schedules.ascend.concat import try_schedule_concat
from torch_tilelang.schedules.ascend.getitem import try_schedule_getitem
from torch_tilelang.schedules.ascend.reshape import try_schedule_reshape
from tvm import te, tirx, topi

from torch_tilelang import GraphConfig
from tests.ascend._helpers import _capture_backend


def _activation_case(producer, activation, device):
    if producer == "cat":
        def model(x, y):
            return activation(torch.cat((x, y), dim=1))

        return model, (torch.ones(2, 5, 4, device=device), torch.ones(2, 3, 4, device=device))

    def model(weight, indices, offsets):
        return activation(torch.nn.functional.embedding_bag(indices, weight, offsets, mode="sum"))

    return model, (
        torch.ones(8, 16, device=device),
        torch.tensor([0, 2, 1, 3, 2, 7], device=device),
        torch.tensor([0, 1, 4], device=device),
    )


@pytest.mark.parametrize("producer", ["cat", "embedding_bag"])
@pytest.mark.parametrize("activation", [torch.relu, torch.sigmoid])
def test_specialized_schedule_rejects_unhandled_activation(producer, activation):
    model, inputs = _activation_case(producer, activation, "cpu")
    baseline = fx_to_relax(torch.fx.symbolic_trace(model), inputs)
    assert kernel_count(baseline) == 2
    for func in baseline.functions.values():
        if isinstance(func, tirx.PrimFunc):
            schedule_primfunc(func)

    # The fused function has exactly the same buffer signature as its producer.
    fused = make_fusion_candidate(baseline)
    assert kernel_count(fused) == 1
    (candidate,) = (f for f in fused.functions.values() if isinstance(f, tirx.PrimFunc))
    with pytest.raises(UnsupportedScheduleError):
        schedule_primfunc(candidate)


def test_concat_checks_input_order_with_equal_shapes():
    left = te.placeholder((2, 5), "float32", name="left")
    right = te.placeholder((2, 5), "float32", name="right")
    joined = topi.concatenate([left, right], axis=1)
    # The kernel copies its inputs in parameter order. Reversing the ABI
    # preserves the shapes and block count but exchanges the two halves.
    assert try_schedule_concat(te.create_prim_func([left, right, joined])) is not None
    swapped = te.create_prim_func([right, left, joined])
    assert try_schedule_concat(swapped) is None


def test_concat_rejects_unhandled_input_transform():
    x = te.placeholder((2, 3), "float32", name="x")
    y = te.placeholder((1, 3), "float32", name="y")
    scaled = te.compute(x.shape, lambda i, j: x[i, j] * 2)
    joined = topi.concatenate([scaled, y], axis=0)
    assert try_schedule_concat(te.create_prim_func([x, y, joined])) is None


def test_square_transpose_is_not_a_flat_copy_or_single_input_concat():
    x = te.placeholder((7, 7), "float32")
    y = te.compute(x.shape, lambda i, j: x[j, i])
    transpose = te.create_prim_func([x, y])
    assert try_schedule_concat(transpose) is None
    assert try_schedule_reshape(transpose) is None


@pytest.mark.parametrize("index_dtype", ["int32", "int64"])
def test_reshape_checks_the_element_mapping(index_dtype):
    x = te.placeholder((3, 4), "float32")
    flat = topi.reshape(x, (12,))
    reversed_flat = te.compute((12,), lambda i: x[2 - i // 4, 3 - i % 4])
    candidate = te.create_prim_func([x, flat], index_dtype).with_attr("global_symbol", "flatten")
    assert try_schedule_reshape(candidate) is not None
    assert try_schedule_reshape(candidate.with_attr("tirx.is_scheduled", True)) is None
    assert try_schedule_reshape(te.create_prim_func([x, reversed_flat], index_dtype)) is None


def test_gather_checks_the_indirect_load():
    x = te.placeholder((2, 3, 5), "float32")
    i = te.placeholder((4,), "int32", name="i")
    j = te.placeholder((4,), "int32", name="j")
    raw = te.compute((2, 4), lambda b, t: x[b, i[t], j[t]], name="getitem")
    assert try_schedule_getitem(te.create_prim_func([x, i, j, raw])) is None
    result = gather(x, i, j)
    assert try_schedule_getitem(te.create_prim_func([x, i, j, result])) is not None
    assert try_schedule_getitem(te.create_prim_func([x, j, i, result])) is None


def test_indexed_dot_marker_requires_the_exact_contraction():
    x = te.placeholder((2, 5, 8), "float32", name="x")
    y = te.placeholder((2, 5, 8), "float32", name="y")
    i = te.placeholder((3,), "int64", name="i")
    j = te.placeholder((3,), "int64", name="j")
    k = te.reduce_axis((0, 8), "k")

    def contract(b, t):
        return te.sum(x[b, tirx.floormod(i[t], 5), k] * y[b, tirx.floormod(j[t], 5), k], axis=k)

    modulo = te.compute((2, 3), contract, name="indexed_dot")
    old = te.create_prim_func([x, y, i, j, modulo]).with_attr("tl.indexed_dot", 1)
    with pytest.raises(UnsupportedScheduleError, match="tl.indexed_dot"):
        schedule_primfunc(old)
    dot = indexed_dot(x, y, i, j)
    func = te.create_prim_func([x, y, i, j, dot]).with_attr("tl.indexed_dot", 1)
    assert schedule_primfunc(func).attrs["tl.graph_schedule"] == "indexed_dot"
    swapped = te.create_prim_func([x, y, j, i, dot]).with_attr("tl.indexed_dot", 1)
    for invalid in (swapped, func.with_attr(TIR_TRANSPOSE_ATTR, [0]), func.with_attr("tl.indexed_dot", 1.0)):
        with pytest.raises(UnsupportedScheduleError, match="tl.indexed_dot"):
            schedule_primfunc(invalid)


def test_grouped_bag_marker_checks_every_result():
    from torch_tilelang.ops.embedding_bag import grouped_embedding_bag

    inputs = []
    for t in range(2):
        inputs.extend([
            te.placeholder((6,), "int64", name=f"idx{t}"),
            te.placeholder((3,), "int64", name=f"off{t}"),
            te.placeholder((7, 8), "float32", name=f"weight{t}"),
        ])
    first, second = grouped_embedding_bag(*inputs)
    func = te.create_prim_func([*inputs, first, second]).with_attr("tl.bag_group", 2)
    assert schedule_primfunc(func).attrs["tl.graph_schedule"] == "grouped_embedding_bag"
    extra = te.compute(second.shape, lambda b, d: second[b, d] + 1)
    fused = te.create_prim_func([*inputs, first, extra]).with_attr("tl.bag_group", 2)
    for invalid in (fused, func.with_attr(KERNEL_ALIGNMENT_ATTR, 1), func.with_attr("tl.indexed_dot", 1)):
        with pytest.raises(UnsupportedScheduleError, match="tl.bag_group"):
            schedule_primfunc(invalid)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("producer", ["cat", "embedding_bag"])
def test_profile_preserves_relu_after_positive_warmup(producer, kernel_count_timer):
    torch._dynamo.reset()
    model, inputs = _activation_case(producer, torch.relu, "npu")
    backend, reports = _capture_backend(GraphConfig(target="ascend"))
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.inference_mode():
        torch.testing.assert_close(compiled(*inputs), model(*inputs))
        # Same signature and storage. Only this second call exposes a lost ReLU.
        inputs[0].neg_()
        torch.testing.assert_close(compiled(*inputs), model(*inputs))

    (report,) = reports
    assert not report.native_nodes
    (part,) = report.partitions
    assert part.compiled and part.compiled_calls == 2 and not part.fallback_calls
    assert part.kernel_count == 2 and not part.fusion_decision.accepted


def _independent_groups(x, y):
    return torch.relu(torch.cat((x, y), dim=1)), torch.relu(x + y) * y


def _scheduled_retries(baseline):
    from torch_tilelang.optimizer import _fusion_runners
    from torch_tilelang.runtime import KernelPool

    # Use the real target scheduler but stop before code generation.
    class SchedulingPool(KernelPool):
        def submit(self, func, config):
            schedule_primfunc(func, config)
            return lambda: func

    return _fusion_runners(baseline, GraphConfig(), SchedulingPool())


def test_partial_fusion_preserves_only_schedulable_groups():
    inputs = (torch.ones(7, 65), torch.ones(7, 65))
    baseline = fx_to_relax(torch.fx.symbolic_trace(_independent_groups), inputs)
    assert kernel_count(baseline) == 5
    assert kernel_count(make_fusion_candidate(baseline)) == 2
    (runner, retry), = _scheduled_retries(baseline)
    assert "Partial fusion" in retry
    assert runner.kernel_count == 3
    assert kernel_count(baseline) == 5


def test_partial_fusion_keeps_existing_projection_retries():
    def graph(x, y, w1, w2, w3, w4):
        projections = tuple(torch.sigmoid(torch.nn.functional.linear(x, w).relu()) for w in (w1, w2, w3, w4))
        return (*projections, (x + y).relu())

    args = (torch.ones(16, 32), torch.ones(16, 32), *(torch.ones(32, 32) for _ in range(4)))
    baseline = fx_to_relax(torch.fx.symbolic_trace(graph), args)
    assert kernel_count(baseline) == 14
    assert sorted(runner.kernel_count for runner, _ in _scheduled_retries(baseline)) == [10, 13]


def test_equivalent_partial_and_projection_groups_only_compete_once():
    def graph(x, y, w):
        return torch.relu(torch.cat((x, y), dim=1)), torch.relu(torch.nn.functional.linear(x, w))

    args = (torch.ones(16, 32), torch.ones(16, 32), torch.ones(32, 32))
    baseline = fx_to_relax(torch.fx.symbolic_trace(graph), args)
    (runner, _), = _scheduled_retries(baseline)
    assert runner.kernel_count == 3


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target", ["ascend", pytest.param("pto", marks=pytest.mark.pto)])
def test_partial_fusion_validates_and_times_the_whole_partition(target, kernel_count_timer):
    torch._dynamo.reset()
    backend, reports = _capture_backend(GraphConfig(target=target))
    compiled = torch.compile(_independent_groups, backend=backend, fullgraph=True, dynamic=False)
    with torch.inference_mode():
        x = torch.ones(7, 65, device="npu")
        y = torch.arange(455, dtype=torch.float32, device="npu").reshape_as(x)
        for inputs in ((x, y), (-x, -y)):
            torch.testing.assert_close(compiled(*inputs), _independent_groups(*inputs), check_stride=True)
    report, = reports
    part, = report.partitions
    assert not report.native_nodes and not part.fallback_calls
    assert part.compiled_calls == 2 and part.kernel_count == 3
    assert kernel_count_timer[0][:2] == (5, 3)
    assert part.fusion_decision.accepted and "Partial fusion" in part.fusion_decision.reason
