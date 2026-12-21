"""用 PyTorch 张量运算实现量化、矩阵乘、Sinkhorn 和稀疏注意力。

改编自 deepseek-v41-mini-repro@e8ac241 的 upstream/upstream_repro.py
（Apache-2.0），供模型直接导入，省去动态模块和算子计数钩子。
"""

import torch
import torch.nn.functional as F


FP8 = torch.float8_e4m3fn
FP4 = torch.float4_e2m1fn_x2
E8 = torch.float8_e8m0fnu
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def act_quant(x, block_size=32, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    blocks = x.float().unflatten(-1, (-1, block_size))
    scale = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448.0
    if scale_fmt is not None:
        scale = scale.log2().ceil().exp2()
    encoded = (blocks / scale).clamp(-448.0, 448.0).to(FP8)
    if inplace:
        return x.copy_((encoded.float() * scale).reshape_as(x))
    # 两种矩阵乘都直接使用量化比例的浮点值。
    return encoded.reshape_as(x), scale.squeeze(-1)


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=E8):
    blocks = x.float().unflatten(-1, (-1, block_size))
    scale = blocks.abs().amax(-1, keepdim=True) / 6.0
    if scale_dtype == FP8:
        scale = scale.clamp_min(2**-9).to(FP8).float()
    else:
        scale = scale.clamp_min(2**-126).log2().ceil().exp2()
    values = blocks / scale
    levels = values.new_tensor(FP4_VALUES)
    boundaries = (levels[1:] + levels[:-1]) * 0.5
    absolute = values.abs().unsqueeze(-1)
    # 恰好位于两个值的中点时，舍入到尾数为偶数的一侧。
    odd = torch.arange(7, device=x.device) % 2 == 1
    codes = ((absolute > boundaries) | ((absolute == boundaries) & odd)).sum(-1)
    if inplace:
        return x.copy_((levels[codes] * values.sign() * scale).reshape_as(x))
    codes = (codes + 8 * (values < 0)).reshape_as(x).to(torch.uint8)
    return (codes[..., ::2] | (codes[..., 1::2] << 4)).view(FP4), scale.squeeze(-1)


def decode_scale(x):
    return (x.view(torch.uint8).float() - 127).exp2() if x.dtype == E8 else x.float()


def fp8_gemm(a, a_s, b, b_s, scale_dtype=None, block_size=32):
    weights = decode_scale(b_s).repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1)
    activations = a.float() * a_s.repeat_interleave(block_size, dim=-1)
    return F.linear(activations, b.float() * weights[: b.shape[0], : b.shape[1]]).bfloat16()


def fp4_gemm(a, a_s, b, b_s, scale_dtype=None, act_block_size=32):
    packed = b.view(torch.uint8).int()
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    levels = a_s.new_tensor(FP4_VALUES)
    weight = levels[(codes & 7).long()] * (1 - 2 * (codes >> 3))
    weight *= decode_scale(b_s).repeat_interleave(32, dim=-1)
    return F.linear(a.float() * a_s.repeat_interleave(act_block_size, dim=-1), weight).bfloat16()


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    sizes = (hc_mult, hc_mult, hc_mult**2)
    pre, post, comb = [
        v * scale + base for v, scale, base in zip(mixes.split(sizes, -1), hc_scale.unbind(), hc_base.split(sizes))
    ]
    comb = comb.unflatten(-1, (hc_mult, hc_mult)).softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre.sigmoid() + eps, 2 * post.sigmoid(), comb


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    batch = torch.arange(q.shape[0], device=q.device)[:, None, None]
    selected = kv[batch, topk_idxs.clamp_min(0).long()].float()
    scores = torch.einsum("bshd,bskd->bshk", q.float(), selected) * softmax_scale
    scores = scores.masked_fill(topk_idxs[:, :, None, :] < 0, -torch.inf)
    sink = attn_sink.reshape(1, 1, -1, 1).expand(*scores.shape[:-1], 1)
    weights = torch.cat((scores, sink), dim=-1).softmax(-1)[..., :-1]
    return torch.einsum("bshk,bskd->bshd", weights, selected).to(q.dtype)
