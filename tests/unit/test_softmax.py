"""Check the semantic Softmax IR and the boundaries of the single-kernel schedules."""

import pytest
import torch

from tests.unit._helpers import kernel_count
from torch_tilelang import UnsupportedGraphError, fx_to_relax, semantics


@pytest.mark.parametrize(
    "shape,dtype,axis,out_dtype,specialized",
    [
        ((4, 128, 128), torch.bfloat16, -1, None, True),
        ((1, 1, 128), torch.bfloat16, 2, torch.bfloat16, True),
        ((4, 128, 128), torch.bfloat16, 1, None, False),
        ((4, 128, 128), torch.bfloat16, -1, torch.float32, False),
        ((4, 128, 128), torch.float16, -1, None, False),
        ((4, 128, 128), torch.float32, -1, torch.bfloat16, False),
        ((4, 2, 129), torch.bfloat16, -1, None, False),
        ((4, 128), torch.bfloat16, -1, None, False),
        ((131072, 128, 128), torch.bfloat16, -1, None, False),
        ((2, 5, 256), torch.float32, 2, None, True),
        ((2, 5, 1024), torch.float32, -1, torch.float32, True),
        ((2, 5, 2048), torch.float32, -1, None, False),
        ((2, 5, 512), torch.float32, 1, None, False),
    ],
    ids=[
        "attention",
        "singleton_rows",
        "middle_axis",
        "fp32_out",
        "fp16_in",
        "fp32_to_bf16",
        "width_129",
        "rank_2",
        "index_overflow",
        "fp32",
        "fp32_max_width",
        "fp32_wide",
        "fp32_middle",
    ],
)
def test_last_axis_softmax_kernel_count(shape, dtype, axis, out_dtype, specialized):
    def model(x):
        return torch.softmax(x, dim=axis, dtype=out_dtype), x

    x = torch.empty(shape, device="meta", dtype=dtype)
    gm = torch.fx.symbolic_trace(model)
    if x.numel() >= 2**31:
        with pytest.raises(UnsupportedGraphError):
            fx_to_relax(gm, (x,))
        return
    mod = fx_to_relax(gm, (x,))
    assert kernel_count(mod) == 1 + int(out_dtype is not None and out_dtype != dtype)
    graph = semantics.trace(gm, (x,))
    result, alias = graph.outputs
    assert result.op == "softmax" and alias is graph.inputs[0]
    assert result.attrs == (axis % len(shape), True)
    assert result.spec.torch_dtype == (out_dtype or dtype)
    if specialized:
        assert kernel_count(mod) == 1
