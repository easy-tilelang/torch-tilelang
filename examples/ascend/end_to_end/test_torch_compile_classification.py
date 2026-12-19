"""Train a small classifier on synthetic data and run inference.

    python examples/ascend/end_to_end/test_torch_compile_classification.py
    python examples/ascend/end_to_end/test_torch_compile_classification.py --backend=npugraph_ex
    python examples/ascend/end_to_end/test_torch_compile_classification.py --backend=tilelang --debug
"""

import argparse

import torch
from torch import nn


BATCH_SIZE = 256
SUPPORTED_DTYPES = ("float32",)


def train_classifier(seed):
    """Train on CPU using independent samples from the same 16 class centers."""
    torch.manual_seed(seed)
    centers = torch.randn(16, 64)

    def sample(size):
        labels = torch.randint(len(centers), (size,))
        return centers[labels] + 1.6 * torch.randn(size, 64), labels

    train_x, train_y = sample(4096)
    test_x, test_y = sample(1024)
    model = nn.Sequential(
        nn.Linear(64, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 16),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
    for _ in range(3):
        for x, y in zip(train_x.split(BATCH_SIZE), train_y.split(BATCH_SIZE)):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x), y).backward()
            optimizer.step()
    return model.eval(), test_x, test_y


def evaluate(logits, labels, reference):
    predictions = logits.argmax(dim=1)
    accuracy = (predictions == labels).float().mean().item()
    metrics = {"准确率": f"{accuracy:.2%}"}
    if reference is not None:
        matches = (predictions == reference.argmax(dim=1)).sum().item()
        metrics["预测一致"] = f"{matches}/{len(labels)}"
    return metrics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="在昇腾上运行推理并检查编译效果")
    parser.add_argument("--device", default="npu:0", help="可见的逻辑设备，默认 npu:0")
    parser.add_argument("--backend", nargs="?", const="", default="", type=str.strip, metavar="NAME",
                        help="torch.compile 后端，如 tilelang、npugraph_ex，省略或留空时使用 Eager")
    parser.add_argument("--debug", nargs="?", const=True, default=False, metavar="DIR",
                        help="启用 TileLang 性能对比和诊断报告，默认目录为 torch_tilelang_debug")
    return parser.parse_args(argv)


@torch.inference_mode()
def infer(model, batches, labels, args):
    def predict(runner):
        return torch.cat([runner(x).cpu() for x in batches])

    backend = args.backend or "eager"
    options = None
    if args.debug:
        if backend in ("tilelang", "torch_tilelang_ascend"):
            options = {"debug": args.debug}
        else:
            print(f"--debug 仅适用于 TileLang，继续使用 {backend}，跳过诊断报告。")

    expected = predict(model)
    if backend == "eager":
        metrics = evaluate(expected, labels, None)
        print(f"Eager  |  准确率 {metrics['准确率']}")
        return

    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False, options=options)
    actual = predict(compiled)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    metrics = evaluate(actual, labels, expected)
    metrics["最大绝对误差"] = f"{(actual - expected).abs().max():.2e}"
    metrics["数值校验"] = "通过"
    print(f"{backend}  |  " + "  |  ".join(f"{k} {v}" for k, v in metrics.items()))


def run(args, device, seed=42, dtype=torch.float32):
    threads = torch.get_num_threads()
    allow_hf32 = torch.npu.matmul.allow_hf32
    try:
        torch.set_num_threads(2)
        torch.npu.matmul.allow_hf32 = False
        print(f"{torch.npu.get_device_name(device)} ({device})  |  batch={BATCH_SIZE}  |  正在准备推理数据和权重…", flush=True)
        model, inputs, labels = train_classifier(seed)
        batches = [x.to(device=device, dtype=dtype) for x in inputs.split(BATCH_SIZE)]
        infer(model.to(device=device, dtype=dtype), batches, labels, args)
    finally:
        torch.npu.matmul.allow_hf32 = allow_hf32
        torch.set_num_threads(threads)


def test_torch_compile_classification(device, dtype, seed):
    run(parse_args(["--backend=tilelang"]), device, seed, dtype)


if __name__ == "__main__":
    args = parse_args()
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        raise SystemExit("未检测到可用的昇腾 NPU，请检查 torch_npu 和设备可见性。")
    device = torch.device(args.device)
    if device.type != "npu":
        raise SystemExit("--device 需要指定 NPU，例如 npu:0")
    torch.npu.set_device(device)
    run(args, device)
