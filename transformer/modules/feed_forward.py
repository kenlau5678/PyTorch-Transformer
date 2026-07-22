"""Position-wise feed-forward alternatives."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer.config import FeedForwardKind


class ReLUFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.gate_projection = nn.Linear(d_model, d_ff, bias=False)
        self.up_projection = nn.Linear(d_model, d_ff, bias=False)
        self.down_projection = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.gate_projection(x)) * self.up_projection(x)
        return self.dropout(self.down_projection(hidden))


def build_feed_forward(
    kind: FeedForwardKind,
    d_model: int,
    d_ff: int,
    dropout: float,
) -> nn.Module:
    if kind == "relu":
        return ReLUFeedForward(d_model, d_ff, dropout)
    if kind == "swiglu":
        return SwiGLU(d_model, d_ff, dropout)
    raise ValueError(f"Unknown feed-forward block: {kind}")
