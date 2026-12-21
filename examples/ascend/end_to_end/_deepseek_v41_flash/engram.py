"""微缩词表的 Engram 哈希表布局和跨步状态。

改编自 DeepSeek-V4.1-Flash-1017@8d74f25 的 inference/engram.py
（MIT，Copyright (c) 2023 DeepSeek）。合成词表的各个 token 归一化后仍然互异。
"""

from dataclasses import dataclass

import numpy as np
import torch
from sympy import nextprime
from torch import nn


def compute_hash_multipliers(layer_ids, max_ngram_size, tokenizer_vocab_size):
    # 每层独立生成奇数乘数，并限制上界，使 token id 与乘数的积不会溢出 int64。
    bound = max(1, np.iinfo(np.int64).max // tokenizer_vocab_size // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(0, bound, size=max_ngram_size, dtype=np.int64)
        rows.append(torch.tensor(values * 2 + 1))
    return torch.stack(rows)


@dataclass(frozen=True)
class EngramLayout:
    max_ngram_size: int
    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]
    primes: tuple[tuple[tuple[int, ...], ...], ...]
    n_heads: int
    head_dim: int

    @classmethod
    def from_args(cls, args):
        layer_ids = tuple(args.engram_layer_ids)
        if not layer_ids:
            return None
        # 每层的每对 (n-gram 长度, 头) 依次分配互异的质数作为桶数。
        current = args.engram_vocab_size - 1
        primes = []
        for _ in layer_ids:
            per_ngram = []
            for _ in range(args.engram_max_ngram_size - 1):
                sizes = []
                for _ in range(args.engram_n_heads):
                    current = nextprime(current)
                    sizes.append(current)
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))
        return cls(
            max_ngram_size=args.engram_max_ngram_size,
            layer_ids=layer_ids,
            num_embeddings=tuple(args.engram_num_embeddings),
            primes=tuple(primes),
            n_heads=args.engram_n_heads,
            head_dim=args.engram_head_dim,
        )


class NgramHashState(nn.Module):
    """记录前缀 token，遇到图像或序列起点就停止向前查找。"""

    DEAD = -1

    def __init__(self, args, layout: EngramLayout):
        super().__init__()
        self.layout = layout
        self.pad_id = args.engram_pad_id
        assert args.vocab_size == args.engram_compressed_vocab_size
        multipliers = compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, args.vocab_size)
        primes = torch.tensor(layout.primes)
        sizes = primes.flatten(1)
        self.register_buffer("primes", primes, persistent=False)
        self.register_buffer("offsets", sizes.cumsum(1) - sizes, persistent=False)
        self.register_buffer("multipliers", multipliers, persistent=False)
        self.register_buffer("token_map", torch.arange(args.vocab_size), persistent=False)
        self.register_buffer("cache", torch.full((args.max_batch_size, args.max_seq_len), self.DEAD), persistent=False)

    def forward(self, input_ids: torch.Tensor, start_pos: int, token_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, seqlen = input_ids.shape
        compressed = self.token_map[input_ids]
        if token_mask is not None:
            compressed = torch.where(token_mask, compressed, self.DEAD)
        self.cache[:batch, start_pos : start_pos + seqlen] = compressed

        positions = torch.arange(start_pos, start_pos + seqlen, device=input_ids.device).expand(batch, seqlen)
        tokens, blocked = [], torch.zeros_like(positions, dtype=torch.bool)
        for shift in range(self.layout.max_ngram_size):
            source = self.cache[:batch].gather(1, (positions - shift).clamp_min(0))
            blocked = blocked | (positions < shift) | (source == self.DEAD)
            tokens.append(torch.where(blocked, self.pad_id, source))
        tokens = torch.stack(tokens, dim=-1)

        # 每多回看一个位置就异或一次，依次得到 2-gram 到最大长度的哈希索引。
        products = tokens.unsqueeze(2) * self.multipliers
        rolling, hashes = products[..., 0], []
        for i in range(1, self.layout.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])
        return torch.cat(hashes, dim=-1) + self.offsets
