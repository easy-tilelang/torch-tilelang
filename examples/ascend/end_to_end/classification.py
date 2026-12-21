"""在 CPU 上用合成数据训练分类器，在 NPU 上对照原生和编译后的推理结果。

    python examples/ascend/end_to_end/classification.py
    python examples/ascend/end_to_end/classification.py --backend=tilelang --debug
"""

import torch
from torch import nn

if __package__:
    from . import _common
else:
    import _common


BATCH_SIZE = 256


def train_classifier():
    """从同一组类别中心分别采样训练集和测试集。"""
    torch.manual_seed(42)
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
    parser = _common.inference_parser("在昇腾上运行分类推理并检查编译效果")
    return parser.parse_args(argv)


@torch.inference_mode()
def infer(model, batches, labels, args):
    def predict(runner):
        return torch.cat([runner(x).cpu() for x in batches])

    expected = predict(model)
    compiled = _common.compile_model(model, args)
    if compiled is None:
        metrics = evaluate(expected, labels, None)
        print(f"Eager  |  准确率 {metrics['准确率']}")
        return

    actual = predict(compiled)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    metrics = evaluate(actual, labels, expected)
    metrics["最大绝对误差"] = f"{(actual - expected).abs().max():.2e}"
    metrics["数值校验"] = "通过"
    print(f"{args.backend}  |  " + "  |  ".join(f"{k} {v}" for k, v in metrics.items()))


if __name__ == "__main__":
    args = parse_args()
    device = _common.setup_device(args.device, BATCH_SIZE)
    model, inputs, labels = train_classifier()
    batches = [x.to(device) for x in inputs.split(BATCH_SIZE)]
    infer(model.to(device), batches, labels, args)
