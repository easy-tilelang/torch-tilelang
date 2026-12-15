"""Check the semantic Softmax IR and the boundaries of the single-kernel schedules."""

import pytest
import torch

from torch_tilelang import fx_to_relax
from torch_tilelang.fusion import kernel_count, output_reduction_flags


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
    ids=["attention", "singleton_rows", "middle_axis", "fp32_out", "fp16_in", "fp32_to_bf16", "width_129", "rank_2", "index_overflow",
         "fp32", "fp32_max_width", "fp32_wide", "fp32_middle"],
)
def test_last_axis_softmax_kernel_count(shape, dtype, axis, out_dtype, specialized):
    def model(x):
        return torch.softmax(x, dim=axis, dtype=out_dtype), x

    x = torch.empty(shape, device="meta", dtype=dtype)
    mod = fx_to_relax(torch.fx.symbolic_trace(model), (x,))
    if specialized:
        assert kernel_count(mod) == 1
    else:
        assert kernel_count(mod) >= 5
    assert output_reduction_flags(mod) == (True, False)
