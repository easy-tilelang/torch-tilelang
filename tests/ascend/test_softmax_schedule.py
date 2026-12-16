"""Recognition and generated code of the standalone last-axis Softmax schedule."""

import pytest
from torch_tilelang.config import _ScheduleConfig
from torch_tilelang.compat.tilelang import lower_for_source
from torch_tilelang.schedules.ascend.softmax import try_schedule_softmax
from torch_tilelang.softmax import SOFTMAX_ATTR, softmax_last_axis
from tvm import te, tirx

from tests._ir import calls, nodes
from tests.ascend._targets import TARGETS


def _program(shape=(2, 7, 128), dtype="bfloat16", index_dtype="int64"):
    x = te.placeholder(shape, dtype, name="input")
    return te.create_prim_func([x, softmax_last_axis(x)], index_dtype).with_attr(SOFTMAX_ATTR, 1)


@pytest.mark.parametrize("index_dtype", ["int32", "int64"])
def test_softmax_replaces_verified_computation(index_dtype):
    func = _program(index_dtype=index_dtype).with_attr("global_symbol", "probs")
    scheduled = try_schedule_softmax(func)
    assert scheduled is not None
    assert scheduled.attrs["tl.graph_schedule"] == "last_axis_softmax"
    assert scheduled.attrs["global_symbol"] == "probs"
    assert [tuple(map(int, scheduled.buffer_map[p].shape)) for p in scheduled.params] == [(2, 7, 128)] * 2
    assert sum(b.name_hint == "SIMT_VF" for b in nodes(scheduled, tirx.SBlock)) == 1
    assert len(calls(scheduled, "tl.tileop.finalize_reducer_v2")) == 2
    assert [str(c.args[1].dtype) for c in calls(scheduled, "tl.reducer_update")] == ["float32"] * 2


@pytest.mark.parametrize("shape,dtype", [((2, 7, 127), "bfloat16"), ((2, 7, 129), "float32")])
def test_softmax_schedule_checks_buffers(shape, dtype):
    assert try_schedule_softmax(_program(shape, dtype)) is None


def test_softmax_requires_marker_and_canonical_dataflow():
    func = _program()
    assert try_schedule_softmax(func.without_attr(SOFTMAX_ATTR)) is None
    assert try_schedule_softmax(func.with_attr(SOFTMAX_ATTR, 1.0)) is None
    # A function with the same shape, tag, reductions and exponentials may
    # compute different values. Never discard the permutation of its rows.
    x = te.placeholder((2, 7, 128), "bfloat16")
    probs = softmax_last_axis(x)
    reversed_rows = te.compute(x.shape, lambda b, m, j: probs[b, 6 - m, j])
    impostor = te.create_prim_func([x, reversed_rows]).with_attr(SOFTMAX_ATTR, 1)
    assert try_schedule_softmax(impostor) is None


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("threads", [37, 128])
def test_softmax_lowers_to_one_vector_function(target, threads):
    config = _ScheduleConfig(target=target, threads=threads)
    source = lower_for_source(try_schedule_softmax(_program(), config), config).kernel_source
    if target == "pto":
        assert source.count("with pto.simt(") == 1
        assert "tl.simt_allreduce_max(" in source and "tl.simt_allreduce_sum(" in source
    else:
        assert source.count("asc_vf_call<") == 1
        assert "AscendAllReduce<tl::MaxOp" in source and "AscendAllReduce<tl::SumOp" in source
