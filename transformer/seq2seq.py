"""Encoder-decoder Transformer assembled from the shared component library."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer.config import Seq2SeqConfig
from transformer.modules.embeddings import LearnedPositionEmbedding, TokenEmbedding
from transformer.modules.encoder import EncoderBlock
from transformer.modules.encoder_decoder import EncoderDecoderBlock
from transformer.modules.normalization import build_normalization


class EncoderDecoderTransformer(nn.Module):
    """Sequence-to-sequence Transformer with teacher forcing and greedy decoding."""

    def __init__(self, config: Seq2SeqConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.source_embedding = TokenEmbedding(
            config.source_vocab_size,
            config.d_model,
            config.scale_embeddings,
        )
        self.target_embedding = TokenEmbedding(
            config.target_vocab_size,
            config.d_model,
            config.scale_embeddings,
        )
        self.source_position = (
            LearnedPositionEmbedding(config.max_source_length, config.d_model)
            if config.position_encoding == "learned"
            else None
        )
        self.target_position = (
            LearnedPositionEmbedding(config.max_target_length, config.d_model)
            if config.position_encoding == "learned"
            else None
        )
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.encoder_layers = nn.ModuleList(
            [EncoderBlock(config) for _ in range(config.num_encoder_layers)]
        )
        self.decoder_layers = nn.ModuleList(
            [EncoderDecoderBlock(config) for _ in range(config.num_decoder_layers)]
        )
        self.encoder_norm = build_normalization(
            config.normalization,
            config.d_model,
            config.norm_eps,
        )
        self.decoder_norm = build_normalization(
            config.normalization,
            config.d_model,
            config.norm_eps,
        )
        self.lm_head = nn.Linear(config.d_model, config.target_vocab_size, bias=False)

        self.apply(self._initialize_weights)
        if config.initialization == "normal":
            for name, parameter in self.named_parameters():
                if name.endswith("output_projection.weight") or name.endswith(
                    "down_projection.weight"
                ):
                    layer_count = config.num_encoder_layers + config.num_decoder_layers
                    nn.init.normal_(
                        parameter,
                        mean=0.0,
                        std=0.02 / math.sqrt(2 * layer_count),
                    )
        if config.tie_target_embeddings:
            self.lm_head.weight = self.target_embedding.weight

    def _initialize_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            if self.config.initialization == "xavier" and module.weight.ndim > 1:
                nn.init.xavier_uniform_(module.weight)
            else:
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def encode(
        self,
        source_ids: torch.Tensor,
        source_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if source_ids.ndim != 2 or source_ids.shape[1] == 0:
            raise ValueError("source_ids must be a non-empty 2D tensor")
        if source_ids.shape[1] > self.config.max_source_length:
            raise ValueError("source sequence exceeds max_source_length")
        if source_padding_mask is None:
            source_padding_mask = source_ids != self.config.pad_token_id
        if source_padding_mask.shape != source_ids.shape:
            raise ValueError("source_padding_mask must match source_ids")
        if not source_padding_mask.any(dim=1).all():
            raise ValueError("every source sequence must contain a non-padding token")

        x = self.source_embedding(source_ids)
        if self.source_position is not None:
            x = self.source_position(x)
        x = self.embedding_dropout(x)
        x = x * source_padding_mask[:, :, None].to(x.dtype)
        for layer in self.encoder_layers:
            x = layer(x, source_padding_mask)
        x = self.encoder_norm(x)
        x = x * source_padding_mask[:, :, None].to(x.dtype)
        return x, source_padding_mask

    def decode(
        self,
        target_ids: torch.Tensor,
        encoder_states: torch.Tensor,
        source_padding_mask: torch.Tensor,
        target_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if target_ids.ndim != 2 or target_ids.shape[1] == 0:
            raise ValueError("target_ids must be a non-empty 2D tensor")
        if target_ids.shape[1] > self.config.max_target_length:
            raise ValueError("target sequence exceeds max_target_length")
        if target_padding_mask is None:
            target_padding_mask = target_ids != self.config.pad_token_id
        if target_padding_mask.shape != target_ids.shape:
            raise ValueError("target_padding_mask must match target_ids")

        x = self.target_embedding(target_ids)
        if self.target_position is not None:
            x = self.target_position(x)
        x = self.embedding_dropout(x)
        x = x * target_padding_mask[:, :, None].to(x.dtype)
        for layer in self.decoder_layers:
            x = layer(
                x,
                encoder_states,
                source_padding_mask,
                target_padding_mask,
            )
        x = self.decoder_norm(x)
        x = x * target_padding_mask[:, :, None].to(x.dtype)
        return self.lm_head(x)

    def forward(
        self,
        source_ids: torch.Tensor,
        target_input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        source_padding_mask: torch.Tensor | None = None,
        target_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if labels is not None and labels.shape != target_input_ids.shape:
            raise ValueError("labels must have the same shape as target_input_ids")
        encoder_states, source_padding_mask = self.encode(
            source_ids,
            source_padding_mask,
        )
        logits = self.decode(
            target_input_ids,
            encoder_states,
            source_padding_mask,
            target_padding_mask,
        )
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                labels.reshape(-1),
                ignore_index=self.config.pad_token_id,
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        source_ids: torch.Tensor,
        bos_token_id: int,
        eos_token_id: int,
        max_new_tokens: int,
        source_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if max_new_tokens + 1 > self.config.max_target_length:
            raise ValueError("generation length exceeds max_target_length")
        was_training = self.training
        self.eval()
        try:
            encoder_states, source_padding_mask = self.encode(
                source_ids,
                source_padding_mask,
            )
            generated = torch.full(
                (source_ids.shape[0], 1),
                bos_token_id,
                dtype=torch.long,
                device=source_ids.device,
            )
            finished = torch.zeros(
                source_ids.shape[0],
                dtype=torch.bool,
                device=source_ids.device,
            )
            for _ in range(max_new_tokens):
                target_mask = generated != self.config.pad_token_id
                logits = self.decode(
                    generated,
                    encoder_states,
                    source_padding_mask,
                    target_mask,
                )
                next_token = logits[:, -1].argmax(dim=-1)
                next_token = torch.where(
                    finished,
                    torch.full_like(next_token, self.config.pad_token_id),
                    next_token,
                )
                generated = torch.cat((generated, next_token[:, None]), dim=1)
                finished = finished | (next_token == eos_token_id)
                if finished.all():
                    break
        finally:
            self.train(was_training)
        return generated
