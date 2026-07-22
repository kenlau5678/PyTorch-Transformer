"""Token and learned position embeddings."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, scale: bool) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.scale = math.sqrt(d_model) if scale else 1.0

    @property
    def weight(self) -> nn.Parameter:
        return self.embedding.weight

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(token_ids) * self.scale


class LearnedPositionEmbedding(nn.Module):
    def __init__(self, block_size: int, d_model: int) -> None:
        super().__init__()
        self.block_size = block_size
        self.embedding = nn.Embedding(block_size, d_model)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        end = offset + x.shape[1]
        if end > self.block_size:
            raise ValueError(f"Position {end} exceeds block_size={self.block_size}")
        positions = torch.arange(offset, end, device=x.device)
        return x + self.embedding(positions)
