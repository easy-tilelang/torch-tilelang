"""Check both standard and explicitly decomposed RMSNorm through torch.compile.

Run directly or with pytest; --device, --dtype and --seed are optional:
    python examples/ascend/test_torch_compile_rmsnorm.py
"""

import sys

import pytest
import torch


pytestmark = pytest.mark.ascend
SUPPORTED_DTYPES = ("float16", "bfloat16", "float32")


class RMSNorm(torch.nn.Module):
    def __init__(self, width, eps=1e-5):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(width) * 0.125 + 1)
        self.eps = eps

    def forward(self, x):
        value = x.float()
        normalized = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
        return normalized.to(x.dtype) * self.weight


@pytest.mark.parametrize("module_cls", [torch.nn.RMSNorm, RMSNorm], ids=["standard", "composed"])
def test_torch_compile_rmsnorm(device, dtype, seed, module_cls):
    torch.manual_seed(seed)
    model = module_cls(128).eval().to(device=device, dtype=dtype)
    compiled = torch.compile(
        model,
        backend="tilelang",
        fullgraph=True,
        dynamic=False,
        options={"strict": True, "fusion": "off"},
    )
    rtol, atol = {
        torch.float16: (1e-2, 1e-2),
        torch.bfloat16: (2e-2, 2e-2),
        torch.float32: (1e-4, 1e-4),
    }[dtype]
    inputs = [
        torch.randn(7, 128, device=device, dtype=dtype) * 0.125,
        torch.zeros(7, 128, device=device, dtype=dtype),
        torch.randn(7, 128, device=device, dtype=dtype) * 2,
    ]
    previous = []
    with torch.no_grad():
        for values in inputs:
            expected = model(values)
            actual = compiled(values)
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol, equal_nan=True)
            for old_output, snapshot in previous:
                torch.testing.assert_close(old_output, snapshot, rtol=0, atol=0, equal_nan=True)
            previous.append((actual, actual.clone()))
        torch.npu.synchronize(device)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
