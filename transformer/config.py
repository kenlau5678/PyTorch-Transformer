"""Configuration and named component combinations."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Literal


NormalizationKind = Literal["layernorm", "rmsnorm"]
PositionKind = Literal["learned", "rope"]
FeedForwardKind = Literal["relu", "swiglu"]
AttentionBackend = Literal["manual", "sdpa"]
InitializationKind = Literal["xavier", "normal"]

PRESET_NAMES = ("learned_mha", "rope_gqa")


@dataclass(frozen=True)
class DecoderConfig:
    """A decoder model assembled from independently selectable components."""

    vocab_size: int
    block_size: int = 128
    d_model: int = 128
    num_layers: int = 6
    num_heads: int = 4
    num_kv_heads: int = 4
    d_ff: int | None = 512
    dropout: float = 0.1
    normalization: NormalizationKind = "layernorm"
    position_encoding: PositionKind = "learned"
    feed_forward: FeedForwardKind = "relu"
    attention_backend: AttentionBackend = "manual"
    tie_embeddings: bool = False
    scale_embeddings: bool = True
    initialization: InitializationKind = "xavier"
    rope_base: float = 10_000.0
    norm_eps: float = 1e-5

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
        if self.position_encoding == "rope" and self.head_dim % 2 != 0:
            raise ValueError("head dimension must be even when using RoPE")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.rope_base <= 0 or self.norm_eps <= 0:
            raise ValueError("rope_base and norm_eps must be positive")
        if self.normalization not in {"layernorm", "rmsnorm"}:
            raise ValueError(f"Unknown normalization: {self.normalization}")
        if self.position_encoding not in {"learned", "rope"}:
            raise ValueError(f"Unknown position encoding: {self.position_encoding}")
        if self.feed_forward not in {"relu", "swiglu"}:
            raise ValueError(f"Unknown feed-forward block: {self.feed_forward}")
        if self.attention_backend not in {"manual", "sdpa"}:
            raise ValueError(f"Unknown attention backend: {self.attention_backend}")
        if self.initialization not in {"xavier", "normal"}:
            raise ValueError(f"Unknown initialization: {self.initialization}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.num_heads

    @property
    def resolved_d_ff(self) -> int:
        if self.d_ff is not None:
            return self.d_ff
        if self.feed_forward == "swiglu":
            return max(64, math.ceil((8 * self.d_model / 3) / 64) * 64)
        return 4 * self.d_model

    def to_dict(self) -> dict[str, int | float | bool | str | None]:
        return asdict(self)


@dataclass(frozen=True)
class Seq2SeqConfig:
    """Configuration for an encoder-decoder Transformer."""

    source_vocab_size: int
    target_vocab_size: int
    max_source_length: int = 64
    max_target_length: int = 64
    d_model: int = 128
    num_encoder_layers: int = 4
    num_decoder_layers: int = 4
    num_heads: int = 4
    num_kv_heads: int = 4
    d_ff: int | None = 512
    dropout: float = 0.1
    normalization: NormalizationKind = "layernorm"
    position_encoding: PositionKind = "learned"
    feed_forward: FeedForwardKind = "relu"
    attention_backend: AttentionBackend = "manual"
    tie_target_embeddings: bool = False
    scale_embeddings: bool = True
    initialization: InitializationKind = "xavier"
    rope_base: float = 10_000.0
    norm_eps: float = 1e-5
    pad_token_id: int = 0

    def validate(self) -> None:
        integer_fields = {
            "source_vocab_size": self.source_vocab_size,
            "target_vocab_size": self.target_vocab_size,
            "max_source_length": self.max_source_length,
            "max_target_length": self.max_target_length,
            "d_model": self.d_model,
            "num_encoder_layers": self.num_encoder_layers,
            "num_decoder_layers": self.num_decoder_layers,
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
        if self.position_encoding == "rope" and self.head_dim % 2 != 0:
            raise ValueError("head dimension must be even when using RoPE")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.rope_base <= 0 or self.norm_eps <= 0:
            raise ValueError("rope_base and norm_eps must be positive")
        if self.pad_token_id < 0:
            raise ValueError("pad_token_id must be non-negative")
        if self.pad_token_id >= min(
            self.source_vocab_size,
            self.target_vocab_size,
        ):
            raise ValueError("pad_token_id must exist in both vocabularies")
        if self.normalization not in {"layernorm", "rmsnorm"}:
            raise ValueError(f"Unknown normalization: {self.normalization}")
        if self.position_encoding not in {"learned", "rope"}:
            raise ValueError(f"Unknown position encoding: {self.position_encoding}")
        if self.feed_forward not in {"relu", "swiglu"}:
            raise ValueError(f"Unknown feed-forward block: {self.feed_forward}")
        if self.attention_backend not in {"manual", "sdpa"}:
            raise ValueError(f"Unknown attention backend: {self.attention_backend}")
        if self.initialization not in {"xavier", "normal"}:
            raise ValueError(f"Unknown initialization: {self.initialization}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.num_heads

    @property
    def block_size(self) -> int:
        """Expose the decoder context length to shared attention modules."""
        return self.max_target_length

    @property
    def resolved_d_ff(self) -> int:
        if self.d_ff is not None:
            return self.d_ff
        if self.feed_forward == "swiglu":
            return max(64, math.ceil((8 * self.d_model / 3) / 64) * 64)
        return 4 * self.d_model

    def to_dict(self) -> dict[str, int | float | bool | str | None]:
        return asdict(self)


def preset_config(
    name: str,
    vocab_size: int,
    **overrides: int | float | bool | str | None,
) -> DecoderConfig:
    """Build a documented component combination, then apply explicit overrides."""
    if name == "learned_mha":
        config = DecoderConfig(vocab_size=vocab_size)
    elif name == "rope_gqa":
        config = DecoderConfig(
            vocab_size=vocab_size,
            block_size=256,
            d_model=256,
            num_layers=8,
            num_heads=8,
            num_kv_heads=2,
            d_ff=None,
            normalization="rmsnorm",
            position_encoding="rope",
            feed_forward="swiglu",
            attention_backend="sdpa",
            tie_embeddings=True,
            scale_embeddings=False,
            initialization="normal",
        )
    else:
        names = ", ".join(PRESET_NAMES)
        raise ValueError(f"Unknown preset {name!r}; choose one of: {names}")
    config = replace(config, **overrides)
    config.validate()
    return config


@dataclass(frozen=True)
class TrainingConfig:
    """Optimization, evaluation, and scheduler settings."""

    batch_size: int = 32
    max_iters: int = 15_000
    eval_interval: int = 250
    eval_iters: int = 100
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    warmup_iters: int = 500
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    seed: int = 1337
    amp: bool = True

    def validate(self) -> None:
        if self.batch_size <= 0 or self.max_iters <= 0:
            raise ValueError("batch_size and max_iters must be positive")
        if self.eval_interval <= 0 or self.eval_iters <= 0:
            raise ValueError("evaluation intervals must be positive")
        if self.learning_rate <= 0 or self.min_learning_rate < 0:
            raise ValueError("learning rates must be non-negative")
        if self.min_learning_rate > self.learning_rate:
            raise ValueError("min_learning_rate cannot exceed learning_rate")
        if not 0 <= self.warmup_iters < self.max_iters:
            raise ValueError("warmup_iters must be in [0, max_iters)")
        if self.weight_decay < 0 or self.grad_clip <= 0:
            raise ValueError("weight_decay and grad_clip are invalid")

    def to_dict(self) -> dict[str, int | float | bool]:
        return asdict(self)
