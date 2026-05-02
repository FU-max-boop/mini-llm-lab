from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class TinyTransformerConfig:
    """Config for small causal-transformer experiments."""

    vocab_size: int
    d_model: int
    num_heads: int = 1
    num_layers: int = 1
    max_seq_len: int | None = None
    use_positional_embeddings: bool = False
    mlp_ratio: int = 2


class TinyTransformerBlock(nn.Module):
    """A configurable causal transformer block for tiny language-model experiments."""

    def __init__(self, d_model: int, num_heads: int = 1, mlp_ratio: int = 2) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_ratio),
            nn.ReLU(),
            nn.Linear(d_model * mlp_ratio, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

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
        x = self.norm1(x + self.out_proj(attn_output))
        x = self.norm2(x + self.mlp(x))
        return x, attn_weights


class TinyTransformerLM(nn.Module):
    """A tiny causal transformer LM that outputs per-position logits."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int = 1,
        num_layers: int = 1,
        max_seq_len: int | None = None,
        use_positional_embeddings: bool = False,
        mlp_ratio: int = 2,
    ) -> None:
        super().__init__()
        if use_positional_embeddings and max_seq_len is None:
            raise ValueError("max_seq_len is required when positional embeddings are enabled")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.use_positional_embeddings = use_positional_embeddings
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = (
            nn.Embedding(max_seq_len, d_model) if use_positional_embeddings else None
        )
        self.blocks = nn.ModuleList(
            [
                TinyTransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                )
                for _ in range(num_layers)
            ]
        )
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        embedded = self.embedding(x)
        if self.position_embedding is not None:
            seq_len = x.size(1)
            if self.max_seq_len is not None and seq_len > self.max_seq_len:
                raise ValueError(
                    f"input seq_len={seq_len} exceeds configured max_seq_len={self.max_seq_len}"
                )
            positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
            embedded = embedded + self.position_embedding(positions)

        hidden_states = embedded
        attn_weights = None
        for block in self.blocks:
            hidden_states, attn_weights = block(hidden_states)
        logits = self.lm_head(hidden_states)
        if attn_weights is None:
            raise RuntimeError("transformer block stack is empty")
        return embedded, hidden_states, attn_weights, logits


@torch.no_grad()
def generate_transformer_tokens(
    model: TinyTransformerLM, prompt: list[int], seq_len: int, steps: int
) -> list[int]:
    """Greedy generation for the tiny transformer language model."""

    model.eval()
    generated = prompt[:]
    for _ in range(steps):
        context = generated[-seq_len:]
        context_tensor = torch.tensor([context], dtype=torch.long)
        _, _, _, logits = model(context_tensor)
        next_token = int(torch.argmax(logits[:, -1, :], dim=-1).item())
        generated.append(next_token)
    return generated
