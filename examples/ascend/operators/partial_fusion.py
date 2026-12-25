"""一个分支无法融合时，另一个分支仍可参与设备选优。"""

import torch
import torch_npu  # noqa: F401 - 注册 NPU 设备

from torch_tilelang import make_backend


def compute(x, y):
    joined = torch.relu(torch.cat((x, y), dim=1))
    scaled = torch.relu(x + y) * y
    return joined, scaled


if __name__ == "__main__":
    torch.manual_seed(0)
    backend = make_backend()
    reports = []

    def capture(graph, inputs):
        run = backend(graph, inputs)
        reports.append(run.graph_report)
        return run

    compiled = torch.compile(compute, backend=capture, fullgraph=True, dynamic=False)
    with torch.inference_mode():
        for _ in range(2):
            x, y = (torch.randn(32, 65, device="npu:0") for _ in range(2))
            torch.testing.assert_close(compiled(x, y), compute(x, y), check_stride=True)

    report, = reports
    part, = report.partitions
    print(f"数值校验通过，最终每次启动 {part.kernel_count} 个内核")
    print(part.fallback_reason or part.fusion_decision.reason)
