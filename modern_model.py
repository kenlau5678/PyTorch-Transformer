"""Modern decoder-only Transformer components.

This module intentionally lives beside ``model.py`` instead of replacing it.
The original implementation remains the readable, from-first-principles
baseline; this version demonstrates techniques used by newer language models.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


KVCache = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class ModernModelConfig:
    """Architecture settings required to rebuild a modern checkpoint."""

    vocab_size: int
    block_size: int = 256
    d_model: int = 256
    num_layers: int = 8
    num_heads: int = 8
    num_kv_heads: int = 2
    d_ff: int | None = None
    dropout: float = 0.1
    rope_base: float = 10_000.0
    rms_norm_eps: float = 1e-5
    tie_embeddings: bool = True

    def validate(self) -> None:
        integer_fields = {
            "vocab_size": self.vocab_size,
            "block_size": self.block_size,
            "d_model": self.d_model,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "num_kv_heads": self.num_kv_heads,
        }
        for name, value in integer_fields.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.d_ff is not None and self.d_ff <= 0:
            raise ValueError("d_ff must be positive when provided")
        if self.d_model % self.num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if (self.d_model // self.num_heads) % 2 != 0:
            raise ValueError("attention head dimension must be even for RoPE")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.rope_base <= 0:
            raise ValueError("rope_base must be positive")
        if self.rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps must be positive")

    @property
    def resolved_d_ff(self) -> int:
        """Return a SwiGLU width close to a conventional 4x ReLU MLP."""
        if self.d_ff is not None:
            return self.d_ff
        width = math.ceil((8 * self.d_model / 3) / 64) * 64
        return max(64, width)

    def to_dict(self) -> dict[str, int | float | bool | None]:
        return asdict(self)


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


class RotaryEmbedding(nn.Module):
    """Precompute rotary frequencies and apply them to queries and keys."""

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
        position_offset: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sequence_length = query.shape[-2]
        end = position_offset + sequence_length
        if end > self.cos.shape[0]:
            raise ValueError(
                f"RoPE position {end} exceeds block_size={self.cos.shape[0]}"
            )
        cos = self.cos[position_offset:end].to(query.dtype)[None, None, :, :]
        sin = self.sin[position_offset:end].to(query.dtype)[None, None, :, :]
        query = query * cos + self.rotate_half(query) * sin
        key = key * cos + self.rotate_half(key) * sin
        return query, key


class SwiGLU(nn.Module):
    """Gated feed-forward network using the SiLU activation."""

    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.gate_projection = nn.Linear(d_model, d_ff, bias=False)
        self.up_projection = nn.Linear(d_model, d_ff, bias=False)
        self.down_projection = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.gate_projection(x)) * self.up_projection(x)
        return self.dropout(self.down_projection(hidden))


class GroupedQueryAttention(nn.Module):
    """Fused QKV attention with RoPE, GQA, SDPA, and compact KV caching."""

    def __init__(self, config: ModernModelConfig, rotary: RotaryEmbedding) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.d_model // config.num_heads
        self.dropout = config.dropout
        self.rotary = rotary

        self.query_width = self.num_heads * self.head_dim
        self.key_value_width = self.num_kv_heads * self.head_dim
        self.qkv_projection = nn.Linear(
            config.d_model,
            self.query_width + 2 * self.key_value_width,
            bias=False,
        )
        self.output_projection = nn.Linear(
            config.d_model,
            config.d_model,
            bias=False,
        )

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
        query, key = self.rotary(query, key, position_offset=past_length)

        if past_key_value is not None:
            past_key, past_value = past_key_value
            key = torch.cat((past_key, key), dim=-2)
            value = torch.cat((past_value, value), dim=-2)

        present = (key, value) if use_cache else None

        # repeat_interleave keeps this compatible with PyTorch 2.1 while the
        # stored cache remains compact at num_kv_heads rather than num_heads.
        repeat_factor = self.num_heads // self.num_kv_heads
        expanded_key = key.repeat_interleave(repeat_factor, dim=1)
        expanded_value = value.repeat_interleave(repeat_factor, dim=1)

        attention_mask = None
        is_causal = past_length == 0
        if past_length > 0 and sequence_length > 1:
            query_positions = past_length + torch.arange(
                sequence_length,
                device=x.device,
            )
            key_positions = torch.arange(key.shape[-2], device=x.device)
            attention_mask = key_positions[None, :] <= query_positions[:, None]

        attention = F.scaled_dot_product_attention(
            query,
            expanded_key,
            expanded_value,
            attn_mask=attention_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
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
        return self.output_projection(attention), present


class ModernDecoderBlock(nn.Module):
    """Pre-normalized attention and SwiGLU residual block."""

    def __init__(self, config: ModernModelConfig, rotary: RotaryEmbedding) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.attention = GroupedQueryAttention(config, rotary)
        self.feed_forward_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.feed_forward = SwiGLU(
            config.d_model,
            config.resolved_d_ff,
            config.dropout,
        )
        self.residual_dropout = nn.Dropout(config.dropout)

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
        x = x + self.residual_dropout(attention)
        x = x + self.feed_forward(self.feed_forward_norm(x))
        return x, present


class ModernGPT(nn.Module):
    """Decoder-only language model using a modern LLM-style architecture."""

    def __init__(self, config: ModernModelConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.embedding_dropout = nn.Dropout(config.dropout)

        head_dim = config.d_model // config.num_heads
        rotary = RotaryEmbedding(head_dim, config.block_size, config.rope_base)
        self.layers = nn.ModuleList(
            [ModernDecoderBlock(config, rotary) for _ in range(config.num_layers)]
        )
        self.final_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._initialize_weights)
        for name, parameter in self.named_parameters():
            if name.endswith("output_projection.weight") or name.endswith(
                "down_projection.weight"
            ):
                nn.init.normal_(
                    parameter,
                    mean=0.0,
                    std=0.02 / math.sqrt(2 * config.num_layers),
                )
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        past_key_values: list[KVCache] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[KVCache] | None]:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (batch_size, seq_len)")
        if token_ids.shape[1] == 0:
            raise ValueError("token_ids must contain at least one token")
        if targets is not None and targets.shape != token_ids.shape:
            raise ValueError("targets must have the same shape as token_ids")
        if targets is not None and past_key_values is not None:
            raise ValueError("targets cannot be combined with a KV cache")
        if past_key_values is not None and len(past_key_values) != len(self.layers):
            raise ValueError("past_key_values must contain one cache per layer")

        past_length = 0 if past_key_values is None else past_key_values[0][0].shape[-2]
        if past_length + token_ids.shape[1] > self.config.block_size:
            raise ValueError("input and cached tokens exceed the configured block_size")

        x = self.embedding_dropout(self.token_embedding(token_ids))
        presents: list[KVCache] | None = [] if use_cache else None
        for index, layer in enumerate(self.layers):
            past = None if past_key_values is None else past_key_values[index]
            x, present = layer(x, past_key_value=past, use_cache=use_cache)
            if presents is not None:
                if present is None:
                    raise RuntimeError("Expected a cache when use_cache=True")
                presents.append(present)

        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
            )
        return logits, loss, presents

    @staticmethod
    def _apply_repetition_penalty(
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        penalty: float,
    ) -> torch.Tensor:
        if penalty == 1.0:
            return logits
        adjusted = logits.clone()
        previous_logits = adjusted.gather(1, token_ids)
        previous_logits = torch.where(
            previous_logits < 0,
            previous_logits * penalty,
            previous_logits / penalty,
        )
        return adjusted.scatter(1, token_ids, previous_logits)

    @staticmethod
    def _apply_top_k_top_p(
        logits: torch.Tensor,
        top_k: int | None,
        top_p: float,
    ) -> torch.Tensor:
        if top_k is not None:
            k = min(top_k, logits.shape[-1])
            threshold = torch.topk(logits, k).values[:, [-1]]
            logits = logits.masked_fill(logits < threshold, float("-inf"))

        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(
                logits,
                descending=True,
                dim=-1,
            )
            cumulative_probabilities = F.softmax(
                sorted_logits,
                dim=-1,
            ).cumsum(dim=-1)
            remove = cumulative_probabilities > top_p
            remove[:, 1:] = remove[:, :-1].clone()
            remove[:, 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            logits = torch.full_like(logits, float("-inf")).scatter(
                1,
                sorted_indices,
                sorted_logits,
            )
        return logits

    @torch.no_grad()
    def generate(
        self,
        token_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        use_kv_cache: bool = True,
    ) -> torch.Tensor:
        """Generate text with top-k/top-p sampling and an optional KV cache."""
        if token_ids.ndim != 2 or token_ids.shape[1] == 0:
            raise ValueError("token_ids must be a non-empty 2D tensor")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive when provided")
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if repetition_penalty < 1.0:
            raise ValueError("repetition_penalty must be at least 1.0")

        was_training = self.training
        self.eval()
        cache: list[KVCache] | None = None
        try:
            for _ in range(max_new_tokens):
                cache_length = 0 if cache is None else cache[0][0].shape[-2]
                if (
                    not use_kv_cache
                    or cache is None
                    or cache_length >= self.config.block_size
                ):
                    context = token_ids[:, -self.config.block_size :]
                    logits, _, cache = self(
                        context,
                        use_cache=use_kv_cache,
                    )
                else:
                    logits, _, cache = self(
                        token_ids[:, -1:],
                        past_key_values=cache,
                        use_cache=True,
                    )

                next_logits = logits[:, -1, :] / temperature
                next_logits = self._apply_repetition_penalty(
                    next_logits,
                    token_ids,
                    repetition_penalty,
                )
                next_logits = self._apply_top_k_top_p(
                    next_logits,
                    top_k,
                    top_p,
                )
                probabilities = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)
                token_ids = torch.cat((token_ids, next_token), dim=1)
        finally:
            self.train(was_training)
        return token_ids


def build_modern_gpt(**kwargs: int | float | bool | None) -> ModernGPT:
    """Build a modern GPT from keyword configuration values."""
    return ModernGPT(ModernModelConfig(**kwargs))
