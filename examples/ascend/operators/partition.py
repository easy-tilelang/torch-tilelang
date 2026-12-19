"""把 ReLU 换成 sin，查看哪些调用留给了 PyTorch，哪些进入了编译分区。"""

import torch
import torch_npu  # noqa: F401 - 注册 NPU 设备

from torch_tilelang import GraphConfig, make_backend


def compute(x, bias):
    return torch.sin(x + bias) * bias


if __name__ == "__main__":
    reports = []
    backend = make_backend(GraphConfig(debug=True))

    def capture(graph, example_inputs):
        run = backend(graph, example_inputs)
        reports.append(run.graph_report)
        return run

    compiled = torch.compile(compute, backend=capture, fullgraph=True, dynamic=False)
    torch.manual_seed(0)
    with torch.inference_mode():
        bias = torch.randn(65, device="npu:0")
        for _ in range(2):
            x = torch.randn(7, 65, device="npu:0")
            torch.testing.assert_close(compiled(x, bias), compute(x, bias))

    # 报告随执行更新，两次调用后再读取累计次数。
    for report in reports:
        for node in report.native_nodes:
            print(f"分区外调用 {node.name}（{node.reason}）")
        for part in report.partitions:
            print(
                f"{part.name}（{', '.join(part.node_names)}）每次启动 {part.kernel_count} 个内核，"
                f"编译执行 {part.compiled_calls} 次，原生执行 {part.native_calls} 次，回退 {part.fallback_calls} 次"
            )
