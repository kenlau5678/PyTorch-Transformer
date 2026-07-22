"""Normalization layers used by Transformer blocks."""

from __future__ import annotations

import torch
import torch.nn as nn

from transformer.config import NormalizationKind


class LayerNorm(nn.Module):
    """Layer normalization implemented directly from its definition."""

    def __init__(self, features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, keepdim=True, unbiased=False)
        normalized = (x - mean) * torch.rsqrt(variance + self.eps)
        return normalized * self.weight + self.bias


class RMSNorm(nn.Module):
    """Root-mean-square normalization without mean subtraction."""

    def __init__(self, features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = x.float() * torch.rsqrt(
            x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps
        )
        return normalized.to(dtype=x.dtype) * self.weight


def build_normalization(
    kind: NormalizationKind,
    features: int,
    eps: float,
) -> nn.Module:
    if kind == "layernorm":
        return LayerNorm(features, eps)
    if kind == "rmsnorm":
        return RMSNorm(features, eps)
    raise ValueError(f"Unknown normalization: {kind}")
