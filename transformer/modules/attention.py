"""Causal self-attention with selectable computation backend and head grouping."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer.config import DecoderConfig
from transformer.modules.position import RotaryEmbedding


KVCache = tuple[torch.Tensor, torch.Tensor]


class CausalSelfAttention(nn.Module):
    """MHA, GQA, or MQA computed manually or through PyTorch SDPA."""

    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.block_size = config.block_size
        self.dropout_probability = config.dropout
        self.backend = config.attention_backend

        self.query_width = self.num_heads * self.head_dim
        self.key_value_width = self.num_kv_heads * self.head_dim
        self.qkv_projection = nn.Linear(
            config.d_model,
            self.query_width + 2 * self.key_value_width,
            bias=False,
        )
        self.output_projection = nn.Linear(config.d_model, config.d_model, bias=False)
        self.output_dropout = nn.Dropout(config.dropout)
        self.attention_dropout = nn.Dropout(config.dropout)
        self.rotary = (
            RotaryEmbedding(config.head_dim, config.block_size, config.rope_base)
            if config.position_encoding == "rope"
            else None
        )
        self.last_attention_weights: torch.Tensor | None = None

    def _split_heads(
        self,
        tensor: torch.Tensor,
        number_of_heads: int,
    ) -> torch.Tensor:
        batch_size, sequence_length, _ = tensor.shape
        return tensor.view(
            batch_size,
            sequence_length,
            number_of_heads,
            self.head_dim,
        ).transpose(1, 2)

    @staticmethod
    def _causal_mask(
        query_length: int,
        key_length: int,
        past_length: int,
        device: torch.device,
    ) -> torch.Tensor:
        query_positions = past_length + torch.arange(query_length, device=device)
        key_positions = torch.arange(key_length, device=device)
        return key_positions[None, :] <= query_positions[:, None]

    def _manual_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        past_length: int,
    ) -> torch.Tensor:
        scores = query @ key.transpose(-2, -1)
        scores = scores * (self.head_dim**-0.5)
        mask = self._causal_mask(
            query.shape[-2],
            key.shape[-2],
            past_length,
            query.device,
        )
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        weights = self.attention_dropout(weights)
        self.last_attention_weights = weights.detach()
        return weights @ value

    def _sdpa_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        past_length: int,
    ) -> torch.Tensor:
        self.last_attention_weights = None
        query_length = query.shape[-2]
        attention_mask = None
        is_causal = past_length == 0
        if past_length > 0 and query_length > 1:
            attention_mask = self._causal_mask(
                query_length,
                key.shape[-2],
                past_length,
                query.device,
            )
        return F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=self.dropout_probability if self.training else 0.0,
            is_causal=is_causal,
        )

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: KVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, KVCache | None]:
        batch_size, sequence_length, _ = x.shape
        past_length = 0 if past_key_value is None else past_key_value[0].shape[-2]

        query, key, value = self.qkv_projection(x).split(
            (self.query_width, self.key_value_width, self.key_value_width),
            dim=-1,
        )
        query = self._split_heads(query, self.num_heads)
        key = self._split_heads(key, self.num_kv_heads)
        value = self._split_heads(value, self.num_kv_heads)
        if self.rotary is not None:
            query, key = self.rotary(query, key, offset=past_length)

        if past_key_value is not None:
            key = torch.cat((past_key_value[0], key), dim=-2)
            value = torch.cat((past_key_value[1], value), dim=-2)
        present = (key, value) if use_cache else None

        repeats = self.num_heads // self.num_kv_heads
        expanded_key = key.repeat_interleave(repeats, dim=1)
        expanded_value = value.repeat_interleave(repeats, dim=1)
        if self.backend == "manual":
            attention = self._manual_attention(
                query,
                expanded_key,
                expanded_value,
                past_length,
            )
        else:
            attention = self._sdpa_attention(
                query,
                expanded_key,
                expanded_value,
                past_length,
            )

        attention = (
            attention.transpose(1, 2)
            .contiguous()
            .view(
                batch_size,
                sequence_length,
                self.num_heads * self.head_dim,
            )
        )
        output = self.output_projection(attention)
        return self.output_dropout(output), present
