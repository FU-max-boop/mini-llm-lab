from __future__ import annotations

import torch
import torch.nn as nn


class TinyNextTokenModel(nn.Module):
    """A minimal next-token model that flattens a context window into one vector."""

    def __init__(self, vocab_size: int, embed_dim: int, context_size: int) -> None:
        super().__init__()
        self.context_size = context_size
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.output = nn.Linear(embed_dim * context_size, vocab_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.embedding(x)
        combined = embedded.reshape(x.size(0), -1)
        logits = self.output(combined)
        return embedded, logits


@torch.no_grad()
def generate_sequence_tokens(
    model: TinyNextTokenModel, prompt: list[int], context_size: int, steps: int
) -> list[int]:
    """Greedy generation for the tiny next-token model."""

    model.eval()
    generated = prompt[:]
    for _ in range(steps):
        context = generated[-context_size:]
        context_tensor = torch.tensor([context], dtype=torch.long)
        _, logits = model(context_tensor)
        next_token = int(torch.argmax(logits, dim=-1).item())
        generated.append(next_token)
    return generated
