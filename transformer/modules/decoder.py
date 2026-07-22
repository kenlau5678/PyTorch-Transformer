"""Composable pre-normalized Transformer decoder block."""

from __future__ import annotations

import torch
import torch.nn as nn

from transformer.config import DecoderConfig
from transformer.modules.attention import CausalSelfAttention, KVCache
from transformer.modules.feed_forward import build_feed_forward
from transformer.modules.normalization import build_normalization


class DecoderBlock(nn.Module):
    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        self.attention_norm = build_normalization(
            config.normalization,
            config.d_model,
            config.norm_eps,
        )
        self.attention = CausalSelfAttention(config)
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
        past_key_value: KVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, KVCache | None]:
        attention, present = self.attention(
            self.attention_norm(x),
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        x = x + attention
        x = x + self.feed_forward(self.feed_forward_norm(x))
        return x, present
