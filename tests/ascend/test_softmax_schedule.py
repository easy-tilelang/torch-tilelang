"""Softmax indexing, reduction precision and target-level code generation."""

import pytest
import torch
from torch_tilelang import UnsupportedGraphError
from torch_tilelang.device import Schedule
from tvm import tirx

from tests._ir import calls, nodes
from tests.ascend._targets import TARGETS
from tests.ascend._programs import single, source


def _program(shape=(2, 7, 128), dtype=torch.bfloat16, threads=256):
    x = torch.empty(shape, dtype=dtype, device="meta")
    return single(lambda x: x.softmax(-1), (x,), Schedule(threads=threads))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_softmax_retains_row_coordinates_and_float32_accumulators(dtype):
    scheduled = _program(dtype=dtype)
    assert scheduled.attrs["tl.graph_schedule"] == "row_reduce"
    assert [tuple(map(int, scheduled.buffer_map[p].shape)) for p in scheduled.params] == [(2, 7, 128)] * 2
    assert sum(b.name_hint == "SIMT_VF" for b in nodes(scheduled, tirx.SBlock)) == 1
    for op in ("max", "sum"):
        (call,) = calls(scheduled, f"tl.warp_reduce_{op}")
        assert str(call.args[0].dtype) == "float32"


@pytest.mark.parametrize("shape,dtype", [((2, 7, 127), torch.bfloat16), ((2, 7, 129), torch.float32)])
def test_softmax_uses_guarded_scalar_loads_for_odd_rows(shape, dtype):
    kernel = _program(shape, dtype)
    assert int(kernel.attrs["tl.graph_vector_width"]) == 1
    assert nodes(kernel, tirx.IfThenElse)


def test_softmax_cannot_discard_a_row_permutation():
    x = torch.empty((2, 7, 128), dtype=torch.bfloat16, device="meta")
    with pytest.raises(UnsupportedGraphError):
        single(lambda x: x.softmax(-1).flip(1), (x,))


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("threads", [37, 128])
def test_softmax_lowers_to_one_vector_function(target, threads):
    code = source(_program(threads=threads), target)
    if target == "pto":
        assert code.count("with pto.simt(") == 1
        assert "tl.redux_max(" in code and "tl.redux_add(" in code
    else:
        assert code.count("asc_vf_call<") == 1
        assert "asc_reduce_max(" in code and "asc_reduce_add(" in code
