"""Decoder-only Transformer components written for KAIN_AI."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 512
    n_layer: int = 2
    n_head: int = 2
    n_embd: int = 64
    block_size: int = 128
    dropout: float = 0.0


def choose_device() -> torch.device:
    """Select CUDA first, Intel XPU second, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * scale.to(x.dtype)) * self.weight


def _rotary(x: Tensor, start: int = 0) -> Tensor:
    """Apply rotary position embedding to [batch, heads, time, head_width]."""
    width = x.size(-1)
    half = width // 2
    if half == 0:
        return x
    positions = torch.arange(start, start + x.size(-2), device=x.device, dtype=torch.float32)
    inv_freq = 1.0 / (10000 ** (torch.arange(half, device=x.device, dtype=torch.float32) / half))
    angles = torch.outer(positions, inv_freq)
    cos, sin = angles.cos().to(x.dtype)[None, None], angles.sin().to(x.dtype)[None, None]
    first, second = x[..., :half], x[..., half:2 * half]
    rotated = torch.cat((first * cos - second * sin, first * sin + second * cos), dim=-1)
    return torch.cat((rotated, x[..., 2 * half:]), dim=-1)


class CausalAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.n_embd % config.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        self.heads = config.n_head
        self.head_width = config.n_embd // config.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.output = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor, cache: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        batch, length, width = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.heads, self.head_width).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        offset = cache[0].size(-2) if cache is not None else 0
        q, k = _rotary(q, offset), _rotary(k, offset)
        if cache is not None:
            k = torch.cat((cache[0], k), dim=-2)
            v = torch.cat((cache[1], v), dim=-2)
        present = (k, v)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_width)
        if cache is None:
            mask = torch.ones(length, length, device=x.device, dtype=torch.bool).tril()
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        else:
            key_positions = torch.arange(k.size(-2), device=x.device)
            query_positions = offset + torch.arange(length, device=x.device)
            scores = scores.masked_fill(key_positions[None, :] > query_positions[:, None], torch.finfo(scores.dtype).min)
        weights = self.dropout(F.softmax(scores.float(), dim=-1).to(scores.dtype))
        output = (weights @ v).transpose(1, 2).contiguous().view(batch, length, width)
        return self.output(output), present


class SwiGLU(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        hidden = (8 * width // 3 + 63) // 64 * 64
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(config.n_embd), RMSNorm(config.n_embd)
        self.attn, self.mlp = CausalAttention(config), SwiGLU(config.n_embd)

    def forward(self, x: Tensor, cache: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        attention, present = self.attn(self.norm1(x), cache)
        x = x + attention
        return x + self.mlp(self.norm2(x)), present


class KainTransformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.norm = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight  # Weight tying keeps the model smaller.
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, tokens: Tensor, targets: Tensor | None = None,
                cache: list[tuple[Tensor, Tensor]] | None = None) -> tuple[Tensor, Tensor | None, list[tuple[Tensor, Tensor]]]:
        if tokens.size(1) > self.config.block_size:
            raise ValueError("Input is longer than the configured block_size")
        x = self.embedding(tokens)
        next_cache = []
        for index, block in enumerate(self.blocks):
            x, present = block(x, cache[index] if cache is not None else None)
            next_cache.append(present)
        logits = self.lm_head(self.norm(x))
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1)) if targets is not None else None
        return logits, loss, next_cache

