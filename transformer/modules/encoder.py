"""Transformer encoder block with bidirectional self-attention."""

from __future__ import annotations

import torch
import torch.nn as nn

from transformer.config import Seq2SeqConfig
from transformer.modules.attention import BidirectionalSelfAttention
from transformer.modules.feed_forward import build_feed_forward
from transformer.modules.normalization import build_normalization


class EncoderBlock(nn.Module):
    def __init__(self, config: Seq2SeqConfig) -> None:
        super().__init__()
        self.attention_norm = build_normalization(
            config.normalization,
            config.d_model,
            config.norm_eps,
        )
        self.attention = BidirectionalSelfAttention(
            d_model=config.d_model,
            num_heads=config.num_heads,
            max_length=config.max_source_length,
            dropout=config.dropout,
            backend=config.attention_backend,
            use_rope=config.position_encoding == "rope",
            rope_base=config.rope_base,
        )
        self.feed_forward_norm = build_normalization(
            config.normalization,
            config.d_model,
            config.norm_eps,
        )
        self.feed_forward = build_feed_forward(
            config.feed_forward,
            config.d_model,
            config.resolved_d_ff,
            config.dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x), padding_mask)
        x = x + self.feed_forward(self.feed_forward_norm(x))
        if padding_mask is not None:
            x = x * padding_mask[:, :, None].to(x.dtype)
        return x
