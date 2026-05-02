from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ModernTinyTransformerConfig:
    """Config for a more LLM-like tiny causal-transformer backbone."""

    vocab_size: int
    d_model: int
    num_heads: int = 2
    num_layers: int = 2
    max_seq_len: int = 8
    mlp_ratio: int = 4


class RMSNorm(nn.Module):
    """A minimal RMSNorm implementation for small bridge experiments."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return x * self.weight


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    rotated = torch.stack((-x2, x1), dim=-1)
    return rotated.flatten(start_dim=-2)


def apply_rope(
    x: torch.Tensor,
    *,
    seq_len: int,
    head_dim: int,
    device: torch.device,
) -> torch.Tensor:
    if head_dim % 2 != 0:
        raise ValueError("RoPE requires an even head_dim")
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freq_seq = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (10000.0 ** (freq_seq / head_dim))
    freqs = torch.outer(positions, inv_freq)
    cos = torch.repeat_interleave(torch.cos(freqs), repeats=2, dim=-1)
    sin = torch.repeat_interleave(torch.sin(freqs), repeats=2, dim=-1)
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return (x * cos) + (rotate_half(x) * sin)


class ModernTinyTransformerBlock(nn.Module):
    """A tiny pre-norm transformer block with RoPE attention and SwiGLU MLP."""

    def __init__(self, d_model: int, num_heads: int = 2, mlp_ratio: int = 4) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.attn_norm = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        hidden_dim = d_model * mlp_ratio
        self.mlp_norm = RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = x.shape

        attn_input = self.attn_norm(x)
        q = self.q_proj(attn_input).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(attn_input).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(attn_input).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, seq_len=seq_len, head_dim=self.head_dim, device=x.device)
        k = apply_rope(k, seq_len=seq_len, head_dim=self.head_dim, device=x.device)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1)
        scores = scores.masked_fill(mask.bool().unsqueeze(0).unsqueeze(0), float("-inf"))
        attn_weights = torch.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, self.d_model)
        )
        x = x + self.out_proj(attn_output)

        mlp_input = self.mlp_norm(x)
        mlp_output = self.down_proj(F.silu(self.gate_proj(mlp_input)) * self.up_proj(mlp_input))
        x = x + mlp_output
        return x, attn_weights


class ModernTinyTransformerLM(nn.Module):
    """A more LLM-like tiny causal transformer for bridge experiments."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int = 2,
        num_layers: int = 2,
        max_seq_len: int = 8,
        mlp_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [
                ModernTinyTransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        seq_len = x.size(1)
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"input seq_len={seq_len} exceeds configured max_seq_len={self.max_seq_len}"
            )
        embedded = self.embedding(x)
        hidden_states = embedded
        attn_weights = None
        for block in self.blocks:
            hidden_states, attn_weights = block(hidden_states)
        hidden_states = self.final_norm(hidden_states)
        logits = self.lm_head(hidden_states)
        if attn_weights is None:
            raise RuntimeError("transformer block stack is empty")
        return embedded, hidden_states, attn_weights, logits
