"""Position transformations used inside attention."""

from __future__ import annotations

import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    """Apply rotary position embeddings to query and key tensors."""

    def __init__(self, head_dim: int, block_size: int, base: float) -> None:
        super().__init__()
        inverse_frequency = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        positions = torch.arange(block_size, dtype=torch.float32)
        frequencies = torch.outer(positions, inverse_frequency)
        angles = torch.cat((frequencies, frequencies), dim=-1)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    @staticmethod
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        first, second = x.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        offset: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        end = offset + query.shape[-2]
        if end > self.cos.shape[0]:
            raise ValueError(f"RoPE position {end} exceeds block size")
        cos = self.cos[offset:end].to(query.dtype)[None, None, :, :]
        sin = self.sin[offset:end].to(query.dtype)[None, None, :, :]
        query = query * cos + self.rotate_half(query) * sin
        key = key * cos + self.rotate_half(key) * sin
        return query, key
