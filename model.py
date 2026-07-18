"""Decoder-only Transformer model used by the local training scripts."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


class InputEmbeddings(nn.Module):
    """Map token IDs to scaled, trainable embedding vectors."""

    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(token_ids) * math.sqrt(self.d_model)


class PositionalEmbeddings(nn.Module):
    """Add learned position information to token embeddings."""

    def __init__(self, d_model: int, block_size: int, dropout: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.block_size = block_size
        self.position_embedding = nn.Embedding(block_size, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, token_embeddings: torch.Tensor) -> torch.Tensor:
        _, seq_len, d_model = token_embeddings.shape
        if seq_len > self.block_size:
            raise ValueError(
                f"Sequence length {seq_len} exceeds block_size={self.block_size}"
            )
        if d_model != self.d_model:
            raise ValueError(f"Expected d_model={self.d_model}, got {d_model}")

        positions = torch.arange(seq_len, device=token_embeddings.device)
        position_vectors = self.position_embedding(positions)
        return self.dropout(token_embeddings + position_vectors)


class LayerNormalization(nn.Module):
    """Normalize the final feature dimension of each token vector."""

    def __init__(self, features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.features = features
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.features:
            raise ValueError(
                f"Expected last dimension {self.features}, got {x.shape[-1]}"
            )

        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, keepdim=True, unbiased=False)
        normalized = (x - mean) / torch.sqrt(variance + self.eps)
        return self.alpha * normalized + self.bias


class FeedForwardBlock(nn.Module):
    """Apply the same two-layer MLP to every sequence position."""

    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualConnection(nn.Module):
    """Apply pre-normalization, a sublayer, dropout, and residual addition."""

    def __init__(self, features: int, dropout: float) -> None:
        super().__init__()
        self.norm = LayerNormalization(features)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        sublayer: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        normalized_x = self.norm(x)
        sublayer_output = sublayer(normalized_x)
        return x + self.dropout(sublayer_output)


class SelfAttentionHead(nn.Module):
    """Compute one head of scaled causal self-attention."""

    def __init__(
        self,
        d_model: int,
        head_size: int,
        block_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.head_size = head_size
        self.block_size = block_size

        self.query = nn.Linear(d_model, head_size, bias=False)
        self.key = nn.Linear(d_model, head_size, bias=False)
        self.value = nn.Linear(d_model, head_size, bias=False)

        causal_mask = torch.tril(
            torch.ones(block_size, block_size, dtype=torch.bool)
        )
        self.register_buffer("causal_mask", causal_mask)
        self.dropout = nn.Dropout(dropout)
        self.attention_weights: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, seq_len, d_model = x.shape
        if d_model != self.d_model:
            raise ValueError(f"Expected d_model={self.d_model}, got {d_model}")
        if seq_len > self.block_size:
            raise ValueError(
                f"Sequence length {seq_len} exceeds block_size={self.block_size}"
            )

        query = self.query(x)
        key = self.key(x)
        value = self.value(x)

        scores = query @ key.transpose(-2, -1)
        scores = scores * (self.head_size**-0.5)
        mask = self.causal_mask[:seq_len, :seq_len]
        scores = scores.masked_fill(~mask, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        self.attention_weights = weights.detach()
        return weights @ value


class MultiHeadAttentionBlock(nn.Module):
    """Run several causal attention heads in parallel and combine them."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        block_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model={d_model} must be divisible by num_heads={num_heads}"
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_size = d_model // num_heads
        self.heads = nn.ModuleList(
            [
                SelfAttentionHead(
                    d_model=d_model,
                    head_size=self.head_size,
                    block_size=block_size,
                    dropout=dropout,
                )
                for _ in range(num_heads)
            ]
        )
        self.output_projection = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        head_outputs = [head(x) for head in self.heads]
        concatenated = torch.cat(head_outputs, dim=-1)
        return self.dropout(self.output_projection(concatenated))

    def get_attention_weights(self) -> torch.Tensor:
        """Return attention maps with shape (batch, heads, time, time)."""
        weights = [head.attention_weights for head in self.heads]
        if any(weight is None for weight in weights):
            raise RuntimeError(
                "Run a forward pass before requesting attention weights"
            )
        return torch.stack(weights, dim=1)  # type: ignore[arg-type]


class DecoderBlock(nn.Module):
    """Combine causal self-attention and a feed-forward sublayer."""

    def __init__(
        self,
        features: int,
        self_attention_block: MultiHeadAttentionBlock,
        feed_forward_block: FeedForwardBlock,
        dropout: float,
    ) -> None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList(
            [
                ResidualConnection(features, dropout),
                ResidualConnection(features, dropout),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.residual_connections[0](x, self.self_attention_block)
        x = self.residual_connections[1](x, self.feed_forward_block)
        return x


class Decoder(nn.Module):
    """Apply a stack of decoder blocks followed by final normalization."""

    def __init__(self, features: int, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class ProjectionLayer(nn.Module):
    """Project decoder features to vocabulary logits."""

    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        self.projection = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(x)


class GPTLanguageModel(nn.Module):
    """A decoder-only character-level language model."""

    def __init__(
        self,
        token_embedding: InputEmbeddings,
        position_embedding: PositionalEmbeddings,
        decoder: Decoder,
        projection_layer: ProjectionLayer,
        block_size: int,
    ) -> None:
        super().__init__()
        self.token_embedding = token_embedding
        self.position_embedding = position_embedding
        self.decoder = decoder
        self.projection_layer = projection_layer
        self.block_size = block_size

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (batch_size, seq_len)")
        if token_ids.shape[1] > self.block_size:
            raise ValueError(
                f"Sequence length {token_ids.shape[1]} exceeds "
                f"block_size={self.block_size}"
            )

        x = self.token_embedding(token_ids)
        x = self.position_embedding(x)
        x = self.decoder(x)
        logits = self.projection_layer(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        token_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Generate tokens autoregressively from an initial prompt."""
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")

        was_training = self.training
        self.eval()

        for _ in range(max_new_tokens):
            context = token_ids[:, -self.block_size :]
            logits, _ = self(context)
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                if top_k <= 0:
                    raise ValueError("top_k must be positive when provided")
                k = min(top_k, logits.shape[-1])
                threshold = torch.topk(logits, k).values[:, [-1]]
                logits = logits.masked_fill(logits < threshold, float("-inf"))

            probabilities = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            token_ids = torch.cat((token_ids, next_token), dim=1)

        self.train(was_training)
        return token_ids


def build_gpt(
    vocab_size: int,
    block_size: int,
    d_model: int = 128,
    num_layers: int = 6,
    num_heads: int = 4,
    dropout: float = 0.1,
    d_ff: int = 512,
) -> GPTLanguageModel:
    """Build and initialize the complete decoder-only GPT model."""
    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if d_model % num_heads != 0:
        raise ValueError("d_model must be divisible by num_heads")

    token_embedding = InputEmbeddings(d_model, vocab_size)
    position_embedding = PositionalEmbeddings(d_model, block_size, dropout)

    decoder_blocks = []
    for _ in range(num_layers):
        attention = MultiHeadAttentionBlock(
            d_model=d_model,
            num_heads=num_heads,
            block_size=block_size,
            dropout=dropout,
        )
        feed_forward = FeedForwardBlock(d_model, d_ff, dropout)
        decoder_blocks.append(
            DecoderBlock(d_model, attention, feed_forward, dropout)
        )

    decoder = Decoder(d_model, nn.ModuleList(decoder_blocks))
    projection = ProjectionLayer(d_model, vocab_size)
    model = GPTLanguageModel(
        token_embedding=token_embedding,
        position_embedding=position_embedding,
        decoder=decoder,
        projection_layer=projection,
        block_size=block_size,
    )

    for parameter in model.parameters():
        if parameter.dim() > 1:
            nn.init.xavier_uniform_(parameter)

    return model
