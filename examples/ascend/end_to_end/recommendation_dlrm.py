"""在昇腾上用两批合成数据验证多表查找和点积交互的整网推理。

    python examples/ascend/end_to_end/recommendation_dlrm.py
    python examples/ascend/end_to_end/recommendation_dlrm.py --backend=tilelang --debug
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


def parse_args(argv=None):
    parser = _common.inference_parser("在昇腾上运行推荐推理并检查编译效果")
    parser.add_argument("--batch-size", type=int, default=256, help="每批样本数，默认 256")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size 需要是正整数")
    return args


@torch.inference_mode()
def infer(model, device, args):
    compiled = _common.compile_model(model, args)
    for batch in range(1, 3):
        inputs = make_batch(args.batch_size, device)
        expected = model(*inputs).cpu()
        scores = expected
        check = ""
        if compiled is not None:
            scores = compiled(*inputs).cpu()
            torch.testing.assert_close(scores, expected, rtol=1e-4, atol=1e-5)
            check = f"  |  最大绝对误差 {(scores - expected).abs().max().item():.2e}  |  数值校验通过"
        print(
            f"{args.backend if compiled is not None else 'Eager'}  |  第 {batch} 批  |  输出形状 {tuple(scores.shape)}"
            f"  |  分数范围 [{scores.min().item():.4f}, {scores.max().item():.4f}]{check}"
        )


if __name__ == "__main__":
    args = parse_args()
    device = _common.setup_device(args.device, args.batch_size)
    torch.manual_seed(0)
    model = RecommendationModel().to(device).eval()
    infer(model, device, args)
