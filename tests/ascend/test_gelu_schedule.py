"""Check FP32 arithmetic and generated code for BF16 exact GELU."""

import pytest
from torch_tilelang import GraphConfig
from torch_tilelang.compat.tilelang import lower_for_source
from torch_tilelang.gelu import gelu_exact_bf16
from torch_tilelang.schedules.ascend.elementwise import schedule_elementwise
from tvm import te

from tests._ir import calls


@pytest.mark.parametrize("target", ["ascend", pytest.param("pto", marks=pytest.mark.pto)])
def test_exact_gelu_lowers_to_one_vector_function(target):
    # This tail uses scalar memory accesses, complementing the aligned FFN.
    x = te.placeholder((7, 65), "bfloat16")
    scheduled = schedule_elementwise(te.create_prim_func([x, gelu_exact_bf16(x)]))
    products = calls(scheduled, "tirx.fabs")
    assert products and all(str(product.dtype) == "float32" for product in products)

    source = lower_for_source(scheduled, GraphConfig(target=target)).kernel_source
    if target == "pto":
        assert source.count("with pto.simt(") == 1 and "pto.absf(" in source
    else:
        assert source.count("asc_vf_call<") == 1 and "fabsf(" in source
