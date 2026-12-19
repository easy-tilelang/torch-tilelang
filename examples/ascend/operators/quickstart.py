"""编译一个 PyTorch 函数，对照原生结果并生成编译报告。"""

import torch
import torch_npu  # noqa: F401 - 注册 NPU 设备


def compute(x, bias):
    return torch.relu(x + bias) * bias


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(7, 65, device="npu:0")
    bias = torch.randn(65, device="npu:0")
    compiled = torch.compile(
        compute, backend="tilelang", fullgraph=True, dynamic=False,
        options={"debug": True},
    )

    with torch.inference_mode():
        actual = compiled(x, bias)
        torch.testing.assert_close(actual, compute(x, bias))
        print("数值校验通过，输出形状为", actual.shape)
