"""Decoder language model assembled from reusable Transformer modules."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer.config import DecoderConfig
from transformer.modules.attention import KVCache
from transformer.modules.decoder import DecoderBlock
from transformer.modules.embeddings import LearnedPositionEmbedding, TokenEmbedding
from transformer.modules.normalization import build_normalization


class DecoderLanguageModel(nn.Module):
    """Autoregressive decoder whose components are selected by DecoderConfig."""

    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.token_embedding = TokenEmbedding(
            config.vocab_size,
            config.d_model,
            config.scale_embeddings,
        )
        self.position_embedding = (
            LearnedPositionEmbedding(config.block_size, config.d_model)
            if config.position_encoding == "learned"
            else None
        )
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList(
            [DecoderBlock(config) for _ in range(config.num_layers)]
        )
        self.final_norm = build_normalization(
            config.normalization,
            config.d_model,
            config.norm_eps,
        )
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._initialize_weights)
        if config.initialization == "normal":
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

    def _initialize_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            if self.config.initialization == "xavier" and module.weight.ndim > 1:
                nn.init.xavier_uniform_(module.weight)
            else:
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        past_key_values: list[KVCache] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[KVCache] | None]:
        if token_ids.ndim != 2 or token_ids.shape[1] == 0:
            raise ValueError("token_ids must be a non-empty 2D tensor")
        if targets is not None and targets.shape != token_ids.shape:
            raise ValueError("targets must have the same shape as token_ids")
        if targets is not None and past_key_values is not None:
            raise ValueError("targets cannot be combined with a KV cache")
        if past_key_values is not None and len(past_key_values) != len(self.layers):
            raise ValueError("past_key_values must contain one cache per layer")

        past_length = 0 if past_key_values is None else past_key_values[0][0].shape[-2]
        if past_length + token_ids.shape[1] > self.config.block_size:
            raise ValueError("input and cached tokens exceed block_size")

        x = self.token_embedding(token_ids)
        if self.position_embedding is not None:
            x = self.position_embedding(x, offset=past_length)
        x = self.embedding_dropout(x)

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

    def attention_maps(self) -> list[torch.Tensor]:
        """Return maps produced by the manual backend in the latest forward pass."""
        maps = [layer.attention.last_attention_weights for layer in self.layers]
        if any(weights is None for weights in maps):
            raise RuntimeError("Attention maps require a manual-attention forward pass")
        return maps  # type: ignore[return-value]

    @staticmethod
    def _filter_logits(
        logits: torch.Tensor,
        top_k: int | None,
        top_p: float,
    ) -> torch.Tensor:
        if top_k is not None:
            k = min(top_k, logits.shape[-1])
            threshold = torch.topk(logits, k).values[:, [-1]]
            logits = logits.masked_fill(logits < threshold, float("-inf"))
        if top_p < 1.0:
            sorted_logits, indices = torch.sort(logits, descending=True, dim=-1)
            cumulative = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
            remove = cumulative > top_p
            remove[:, 1:] = remove[:, :-1].clone()
            remove[:, 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            logits = torch.full_like(logits, float("-inf")).scatter(
                1,
                indices,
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
        if token_ids.ndim != 2 or token_ids.shape[1] == 0:
            raise ValueError("token_ids must be a non-empty 2D tensor")
        if max_new_tokens < 0 or temperature <= 0:
            raise ValueError("Invalid generation length or temperature")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive when provided")
        if not 0.0 < top_p <= 1.0 or repetition_penalty < 1.0:
            raise ValueError("Invalid top_p or repetition_penalty")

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
                    logits, _, cache = self(context, use_cache=use_kv_cache)
                else:
                    logits, _, cache = self(
                        token_ids[:, -1:],
                        past_key_values=cache,
                        use_cache=True,
                    )

                next_logits = logits[:, -1, :] / temperature
                if repetition_penalty != 1.0:
                    previous = next_logits.gather(1, token_ids)
                    previous = torch.where(
                        previous < 0,
                        previous * repetition_penalty,
                        previous / repetition_penalty,
                    )
                    next_logits = next_logits.clone().scatter(1, token_ids, previous)
                next_logits = self._filter_logits(next_logits, top_k, top_p)
                probabilities = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)
                token_ids = torch.cat((token_ids, next_token), dim=1)
        finally:
            self.train(was_training)
        return token_ids
