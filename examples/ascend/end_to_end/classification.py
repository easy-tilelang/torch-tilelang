"""在 CPU 上用合成数据训练分类器，在 NPU 上对照原生和编译后的推理结果。

    python examples/ascend/end_to_end/classification.py
    python examples/ascend/end_to_end/classification.py --debug
    python examples/ascend/end_to_end/classification.py --benchmark
"""

from functools import partial

import torch
from torch import nn

if __package__:
    from . import _common
else:
    import _common


TRAIN_BATCH_SIZE = 256


def train_classifier(num_samples):
    """从同一组类别中心分别采样训练集和测试集。"""
    torch.manual_seed(42)
    centers = torch.randn(16, 64)

    def sample(size):
        labels = torch.randint(len(centers), (size,))
        return centers[labels] + 1.6 * torch.randn(size, 64), labels

    train_x, train_y = sample(4096)
    # 固定初始化模型前的采样量，避免推理批次改变初始权重。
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
        for x, y in zip(train_x.split(TRAIN_BATCH_SIZE), train_y.split(TRAIN_BATCH_SIZE)):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x), y).backward()
            optimizer.step()
    if num_samples > len(test_y):
        extra_x, extra_y = sample(num_samples - len(test_y))
        test_x = torch.cat((test_x, extra_x))
        test_y = torch.cat((test_y, extra_y))
    return model.eval(), test_x[:num_samples], test_y[:num_samples]


def evaluate(logits, reference, *, labels):
    predictions = logits.argmax(dim=1)
    accuracy = (predictions == labels).float().mean().item()
    metrics = {"准确率": f"{accuracy:.2%}"}
    if reference is not None:
        matches = (predictions == reference.argmax(dim=1)).sum().item()
        metrics["预测一致"] = f"{matches}/{len(labels)}"
    return metrics


if __name__ == "__main__":
    args = _common.parse_args("在昇腾上运行分类推理并检查编译效果")
    device = _common.setup_device(args)
    model, inputs, labels = train_classifier(args.batch_size * args.num_batches)
    batches = ((x.to(device),) for x in inputs.split(args.batch_size))
    _common.run_inference(model.to(device), batches, args, partial(evaluate, labels=labels), atol=1e-4, title="线性分类")
