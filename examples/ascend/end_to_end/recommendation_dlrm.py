"""在昇腾上用合成数据验证多表查找和点积交互的整网推理。

    python examples/ascend/end_to_end/recommendation_dlrm.py
    python examples/ascend/end_to_end/recommendation_dlrm.py --debug
    python examples/ascend/end_to_end/recommendation_dlrm.py --benchmark
"""

import torch
from torch import nn

if __package__:
    from . import _common
else:
    import _common


DENSE_DIM = 13
EMBEDDING_DIM = 16
TABLE_SIZES = (1000, 1200, 800, 2000)
IDS_PER_SAMPLE = 5


class RecommendationModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bottom = nn.Sequential(
            nn.Linear(DENSE_DIM, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, EMBEDDING_DIM), nn.ReLU(),
        )
        self.tables = nn.ModuleList(nn.EmbeddingBag(size, EMBEDDING_DIM, mode="sum") for size in TABLE_SIZES)

        # 严格下三角为每对不同的特征保留一个点积。索引随模型一起迁移到设备。
        features = 1 + len(self.tables)
        rows, cols = torch.tril_indices(features, features, offset=-1)
        self.register_buffer("rows", rows.clone(), persistent=False)
        self.register_buffer("cols", cols.clone(), persistent=False)
        self.top = nn.Sequential(
            nn.Linear(EMBEDDING_DIM + rows.numel(), 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1), nn.Sigmoid(),
        )

    def forward(self, dense, indices, offsets):
        x = self.bottom(dense)
        embeddings = [table(ids, starts) for table, ids, starts in zip(self.tables, indices, offsets)]
        features = torch.cat([x, *embeddings], dim=1).view(x.shape[0], -1, EMBEDDING_DIM)
        products = torch.bmm(features, features.transpose(1, 2))
        interactions = products[:, self.rows, self.cols]
        return self.top(torch.cat([x, interactions], dim=1))


def make_batch(batch_size, device):
    dense = torch.randn(batch_size, DENSE_DIM, device=device)
    indices, offsets = [], []
    for size in TABLE_SIZES:
        indices.append(torch.randint(size, (batch_size * IDS_PER_SAMPLE,), device=device))
        offsets.append(torch.arange(batch_size, device=device) * IDS_PER_SAMPLE)
    return dense, indices, offsets


def evaluate(scores, _reference):
    return {
        "输出形状": tuple(scores.shape),
        "分数范围": f"[{scores.min().item():.4f}, {scores.max().item():.4f}]",
    }


if __name__ == "__main__":
    args = _common.parse_args("在昇腾上运行推荐推理并检查编译效果")
    device = _common.setup_device(args)
    torch.manual_seed(0)
    model = RecommendationModel().to(device).eval()
    batches = (make_batch(args.batch_size, device) for _ in range(args.num_batches))
    _common.run_inference(model, batches, args, evaluate, atol=1e-5, title="DLRM 推荐推理")
