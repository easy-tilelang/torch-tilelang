"""微缩配置的合成权重和图文输入。

改编自 deepseek-v41-mini-repro@e8ac241 的 upstream/upstream_repro.py
（Apache-2.0），使用本地模型和合成词表，不需要加载分词器或权重文件。
"""

import torch

from .kernel import E8, FP4, FP8
from .model import ModelArgs, Transformer
from .vision import IMAGE, IMAGE_END, IMAGE_NEW_LINE, IMAGE_START, TEXT, ImageInput


@torch.inference_mode()
def make_model(device):
    # 在 CPU 上按参数顺序初始化。FP4 和 E8M0 是存储类型，直接写入底层字节。
    model = Transformer(ModelArgs()).eval()
    for name, param in model.named_parameters():
        if param.dtype == E8:
            param.view(torch.uint8).fill_(121)  # 2^-6
        elif param.dtype == FP4:
            param.view(torch.uint8).random_(0, 256)
        elif param.dtype == FP8:
            param.copy_(torch.randn(param.shape, dtype=torch.float32).clamp(-4, 4).to(FP8))
        elif name.endswith(("norm.weight", "q_weight", "k_weight")):
            param.fill_(1)
        else:
            param.normal_(0, 0.06)
    return model.to(device)


def make_prompt(device):
    args = ModelArgs()
    # 一张图的 patch 经过下采样恰好产生一个视觉 token。
    side, patch = args.vision_downsample_ratio, args.vision_patch_size
    patches = torch.randn(side * side, 3, patch, patch, dtype=torch.bfloat16, device="cpu").to(device)
    types = torch.tensor([IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END], device=device)
    image = ImageInput(1, patches, side, side, types)
    span = slice(image.start, image.start + types.numel())

    # 13 个位置会越过环形窗口边界，并为压缩比 2 的下一组留一个待配对的位置。
    length = 13
    tokens = torch.arange(3, 3 + length, device=device).reshape(1, -1)
    tokens[:, span] = args.image_token_id
    token_types = torch.full_like(tokens, TEXT)
    token_types[:, span] = types
    return {"input_ids": tokens, "images": [[image]], "token_types": token_types}
