"""Transformer decoder block with causal self- and encoder cross-attention."""

from __future__ import annotations

import torch
import torch.nn as nn

from transformer.config import Seq2SeqConfig
from transformer.modules.attention import CausalSelfAttention, CrossAttention
from transformer.modules.feed_forward import build_feed_forward
from transformer.modules.normalization import build_normalization


class EncoderDecoderBlock(nn.Module):
    def __init__(self, config: Seq2SeqConfig) -> None:
        super().__init__()
        self.self_attention_norm = build_normalization(
            config.normalization,
            config.d_model,
            config.norm_eps,
        )
        self.self_attention = CausalSelfAttention(config)
        self.cross_attention_norm = build_normalization(
            config.normalization,
            config.d_model,
            config.norm_eps,
        )
        self.cross_attention = CrossAttention(
            config.d_model,
            config.num_heads,
            config.num_kv_heads,
            config.dropout,
            config.attention_backend,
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
        encoder_states: torch.Tensor,
        source_padding_mask: torch.Tensor | None = None,
        target_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self_attention, _ = self.self_attention(
            self.self_attention_norm(x),
            padding_mask=target_padding_mask,
        )
        x = x + self_attention
        cross_attention = self.cross_attention(
            self.cross_attention_norm(x),
            encoder_states,
            source_padding_mask=source_padding_mask,
            target_padding_mask=target_padding_mask,
        )
        x = x + cross_attention
        x = x + self.feed_forward(self.feed_forward_norm(x))
        if target_padding_mask is not None:
            x = x * target_padding_mask[:, :, None].to(x.dtype)
        return x
