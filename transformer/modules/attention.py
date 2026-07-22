"""Causal self-attention with selectable computation backend and head grouping."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer.config import DecoderConfig, Seq2SeqConfig
from transformer.modules.position import RotaryEmbedding


KVCache = tuple[torch.Tensor, torch.Tensor]


class CausalSelfAttention(nn.Module):
    """MHA, GQA, or MQA computed manually or through PyTorch SDPA."""

    def __init__(self, config: DecoderConfig | Seq2SeqConfig) -> None:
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
        padding_mask: torch.Tensor | None,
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
        if padding_mask is not None:
            if padding_mask.shape != (query.shape[0], key.shape[-2]):
                raise ValueError("padding_mask must match batch and key length")
            scores = scores.masked_fill(
                ~padding_mask[:, None, None, :],
                float("-inf"),
            )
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
        padding_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        self.last_attention_weights = None
        query_length = query.shape[-2]
        attention_mask = None
        is_causal = past_length == 0
        if padding_mask is not None:
            if padding_mask.shape != (query.shape[0], key.shape[-2]):
                raise ValueError("padding_mask must match batch and key length")
            causal = self._causal_mask(
                query_length,
                key.shape[-2],
                past_length,
                query.device,
            )
            attention_mask = causal[None, None, :, :] & padding_mask[:, None, None, :]
            is_causal = False
        elif past_length > 0 and query_length > 1:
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
        padding_mask: torch.Tensor | None = None,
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
                padding_mask,
            )
        else:
            attention = self._sdpa_attention(
                query,
                expanded_key,
                expanded_value,
                past_length,
                padding_mask,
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
        output = self.output_dropout(self.output_projection(attention))
        if padding_mask is not None:
            output = output * padding_mask[:, -sequence_length:, None].to(output.dtype)
        return output, present


class BidirectionalSelfAttention(nn.Module):
    """Encoder self-attention with source padding-mask support."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_length: int,
        dropout: float,
        backend: str,
        use_rope: bool,
        rope_base: float,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout_probability = dropout
        self.backend = backend
        self.qkv_projection = nn.Linear(d_model, 3 * d_model, bias=False)
        self.output_projection = nn.Linear(d_model, d_model, bias=False)
        self.output_dropout = nn.Dropout(dropout)
        self.attention_dropout = nn.Dropout(dropout)
        self.rotary = (
            RotaryEmbedding(self.head_dim, max_length, rope_base) if use_rope else None
        )
        self.last_attention_weights: torch.Tensor | None = None

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, _ = tensor.shape
        return tensor.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, sequence_length, d_model = x.shape
        query, key, value = self.qkv_projection(x).chunk(3, dim=-1)
        query = self._split_heads(query)
        key = self._split_heads(key)
        value = self._split_heads(value)
        if self.rotary is not None:
            query, key = self.rotary(query, key, offset=0)

        attention_mask = None
        if padding_mask is not None:
            if padding_mask.shape != (batch_size, sequence_length):
                raise ValueError("source padding mask has the wrong shape")
            attention_mask = padding_mask[:, None, None, :]

        if self.backend == "manual":
            scores = (query @ key.transpose(-2, -1)) * (self.head_dim**-0.5)
            if attention_mask is not None:
                scores = scores.masked_fill(~attention_mask, float("-inf"))
            weights = self.attention_dropout(F.softmax(scores, dim=-1))
            self.last_attention_weights = weights.detach()
            attention = weights @ value
        else:
            self.last_attention_weights = None
            attention = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=attention_mask,
                dropout_p=self.dropout_probability if self.training else 0.0,
            )

        attention = (
            attention.transpose(1, 2)
            .contiguous()
            .view(
                batch_size,
                sequence_length,
                d_model,
            )
        )
        output = self.output_dropout(self.output_projection(attention))
        if padding_mask is not None:
            output = output * padding_mask[:, :, None].to(output.dtype)
        return output


class CrossAttention(nn.Module):
    """Decoder-to-encoder attention with grouped key/value heads."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        dropout: float,
        backend: str,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0 or num_heads % num_kv_heads != 0:
            raise ValueError("Invalid query and key/value head counts")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_heads
        self.dropout_probability = dropout
        self.backend = backend
        self.query_projection = nn.Linear(d_model, d_model, bias=False)
        self.key_value_projection = nn.Linear(
            d_model,
            2 * num_kv_heads * self.head_dim,
            bias=False,
        )
        self.output_projection = nn.Linear(d_model, d_model, bias=False)
        self.output_dropout = nn.Dropout(dropout)
        self.attention_dropout = nn.Dropout(dropout)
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

    def forward(
        self,
        decoder_states: torch.Tensor,
        encoder_states: torch.Tensor,
        source_padding_mask: torch.Tensor | None = None,
        target_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, target_length, d_model = decoder_states.shape
        source_length = encoder_states.shape[1]
        query = self._split_heads(
            self.query_projection(decoder_states),
            self.num_heads,
        )
        key, value = self.key_value_projection(encoder_states).chunk(2, dim=-1)
        key = self._split_heads(key, self.num_kv_heads)
        value = self._split_heads(value, self.num_kv_heads)
        repeats = self.num_heads // self.num_kv_heads
        key = key.repeat_interleave(repeats, dim=1)
        value = value.repeat_interleave(repeats, dim=1)

        attention_mask = None
        if source_padding_mask is not None:
            if source_padding_mask.shape != (batch_size, source_length):
                raise ValueError("source padding mask has the wrong shape")
            attention_mask = source_padding_mask[:, None, None, :]

        if self.backend == "manual":
            scores = (query @ key.transpose(-2, -1)) * (self.head_dim**-0.5)
            if attention_mask is not None:
                scores = scores.masked_fill(~attention_mask, float("-inf"))
            weights = self.attention_dropout(F.softmax(scores, dim=-1))
            self.last_attention_weights = weights.detach()
            attention = weights @ value
        else:
            self.last_attention_weights = None
            attention = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=attention_mask,
                dropout_p=self.dropout_probability if self.training else 0.0,
            )

        attention = (
            attention.transpose(1, 2)
            .contiguous()
            .view(
                batch_size,
                target_length,
                d_model,
            )
        )
        output = self.output_dropout(self.output_projection(attention))
        if target_padding_mask is not None:
            if target_padding_mask.shape != (batch_size, target_length):
                raise ValueError("target padding mask has the wrong shape")
            output = output * target_padding_mask[:, :, None].to(output.dtype)
        return output
