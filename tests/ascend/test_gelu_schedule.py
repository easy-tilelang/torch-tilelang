"""Check FP32 arithmetic and generated code for BF16 exact GELU."""

import pytest
import torch
from tvm import tirx

from tests._ir import nodes
from tests.ascend._targets import TARGETS
from tests.ascend._programs import single, source


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("width,lanes", [(65, 1), (128, 4)])
def test_exact_gelu_lowers_to_one_vector_function(target, width, lanes):
    x = torch.empty((7, width), dtype=torch.bfloat16, device="meta")
    scheduled = single(lambda x: torch.nn.functional.gelu(x), (x,))
    products = nodes(scheduled, tirx.Mul)
    assert any(str(product.dtype) == "float32" for product in products)
    assert all(str(product.dtype) != "bfloat16" for product in products)
    assert int(scheduled.attrs["tl.graph_vector_width"]) == lanes
    code = source(scheduled, target)
    assert code.count("with pto.simt(" if target == "pto" else "asc_vf_call<") == 1
