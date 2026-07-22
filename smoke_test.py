"""Fast checks for component combinations, causality, and generation."""

import torch

from transformer.config import DecoderConfig, Seq2SeqConfig, preset_config
from transformer.model import DecoderLanguageModel
from transformer.modules import LayerNorm, RMSNorm, ReLUFeedForward, SwiGLU
from transformer.seq2seq import EncoderDecoderTransformer


def assert_causal(model: DecoderLanguageModel) -> None:
    original = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    modified = torch.tensor([[1, 2, 3, 4, 20, 21, 22, 23]])
    model.eval()
    with torch.no_grad():
        first, _, _ = model(original)
        second, _, _ = model(modified)
    assert torch.allclose(first[:, :4], second[:, :4], atol=1e-5)


def assert_cache_equivalence(model: DecoderLanguageModel) -> None:
    sequence = torch.tensor([[1, 2, 3, 4, 5, 6]])
    model.eval()
    with torch.no_grad():
        full_logits, _, _ = model(sequence)
        _, _, cache = model(sequence[:, :-1], use_cache=True)
        assert cache is not None
        cached_logits, _, updated = model(
            sequence[:, -1:],
            past_key_values=cache,
            use_cache=True,
        )
    assert updated is not None
    assert torch.allclose(full_logits[:, -1], cached_logits[:, -1], atol=1e-5)


def build_small(preset: str) -> DecoderLanguageModel:
    config = preset_config(
        preset,
        vocab_size=32,
        block_size=16,
        d_model=32,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2 if preset == "rope_gqa" else 4,
        d_ff=64,
        dropout=0.0,
    )
    return DecoderLanguageModel(config)


def assert_encoder_decoder() -> None:
    config = Seq2SeqConfig(
        source_vocab_size=40,
        target_vocab_size=48,
        max_source_length=12,
        max_target_length=12,
        d_model=32,
        num_encoder_layers=2,
        num_decoder_layers=2,
        num_heads=4,
        num_kv_heads=2,
        d_ff=64,
        dropout=0.0,
        attention_backend="manual",
    )
    model = EncoderDecoderTransformer(config)
    source = torch.tensor([[1, 4, 5, 2, 0, 0], [1, 6, 2, 0, 0, 0]])
    source_mask = source != 0
    target = torch.tensor([[1, 8, 9, 10, 0], [1, 11, 12, 0, 0]])
    target_mask = target != 0
    labels = torch.tensor([[8, 9, 10, 2, 0], [11, 12, 2, 0, 0]])

    logits, loss = model(source, target, labels, source_mask, target_mask)
    assert logits.shape == (2, 5, 48)
    assert loss is not None and torch.isfinite(loss)

    # Masked source tokens must not affect the output or receive attention.
    modified_source = source.clone()
    modified_source[~source_mask] = 39
    model.eval()
    with torch.no_grad():
        original_logits, _ = model(
            source,
            target,
            source_padding_mask=source_mask,
            target_padding_mask=target_mask,
        )
        modified_logits, _ = model(
            modified_source,
            target,
            source_padding_mask=source_mask,
            target_padding_mask=target_mask,
        )
    assert torch.allclose(original_logits, modified_logits, atol=1e-5)
    cross_weights = model.decoder_layers[0].cross_attention.last_attention_weights
    assert cross_weights is not None
    assert torch.count_nonzero(cross_weights[0, :, :, 4:]) == 0

    # Decoder self-attention stays causal while cross-attending to the source.
    changed_target = target.clone()
    changed_target[:, 3:] = torch.tensor([[20, 0], [21, 0]])
    changed_mask = changed_target != 0
    with torch.no_grad():
        changed_logits, _ = model(
            source,
            changed_target,
            source_padding_mask=source_mask,
            target_padding_mask=changed_mask,
        )
    assert torch.allclose(original_logits[:, :3], changed_logits[:, :3], atol=1e-5)

    generated = model.generate(source[:1], 1, 2, 6, source_mask[:1])
    assert generated.shape[0] == 1 and generated.shape[1] <= 7
    assert generated[0, 0].item() == 1

    # RoPE, RMSNorm, SwiGLU, SDPA, and GQA are also composable here.
    rope_config = Seq2SeqConfig(
        source_vocab_size=40,
        target_vocab_size=48,
        max_source_length=12,
        max_target_length=12,
        d_model=32,
        num_encoder_layers=1,
        num_decoder_layers=1,
        num_heads=4,
        num_kv_heads=2,
        d_ff=64,
        dropout=0.0,
        normalization="rmsnorm",
        position_encoding="rope",
        feed_forward="swiglu",
        attention_backend="sdpa",
    )
    rope_model = EncoderDecoderTransformer(rope_config)
    rope_logits, rope_loss = rope_model(
        source,
        target,
        labels,
        source_mask,
        target_mask,
    )
    assert rope_logits.shape == logits.shape
    assert rope_loss is not None and torch.isfinite(rope_loss)


def assert_seq2seq_training() -> None:
    """A tiny fixed translation batch should be learnable end to end."""
    config = Seq2SeqConfig(
        source_vocab_size=20,
        target_vocab_size=20,
        max_source_length=8,
        max_target_length=8,
        d_model=16,
        num_encoder_layers=1,
        num_decoder_layers=1,
        num_heads=4,
        num_kv_heads=2,
        d_ff=32,
        dropout=0.0,
    )
    model = EncoderDecoderTransformer(config)
    source = torch.tensor([[1, 4, 5, 2, 0], [1, 6, 7, 2, 0]])
    target = torch.tensor([[1, 8, 9, 0], [1, 10, 11, 0]])
    labels = torch.tensor([[8, 9, 2, 0], [10, 11, 2, 0]])
    source_mask = source != 0
    target_mask = target != 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    _, initial_loss = model(source, target, labels, source_mask, target_mask)
    assert initial_loss is not None
    for _ in range(30):
        _, loss = model(source, target, labels, source_mask, target_mask)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    _, final_loss = model(source, target, labels, source_mask, target_mask)
    assert final_loss is not None and final_loss < initial_loss


def main() -> None:
    torch.manual_seed(1337)
    for preset in ("learned_mha", "rope_gqa"):
        model = build_small(preset)
        token_ids = torch.randint(0, 32, (2, 12))
        targets = torch.randint(0, 32, (2, 12))
        logits, loss, cache = model(token_ids, targets)
        assert logits.shape == (2, 12, 32)
        assert loss is not None and torch.isfinite(loss)
        assert cache is None
        assert_causal(model)
        assert_cache_equivalence(model)

        generated = model.generate(
            token_ids[:1, :4],
            max_new_tokens=20,
            top_k=10,
            top_p=0.9,
        )
        assert generated.shape == (1, 24)
        if preset == "learned_mha":
            maps = model.attention_maps()
            assert maps[0].shape[1:] == (4, 16, 16)
        else:
            assert (
                model.token_embedding.weight.data_ptr()
                == model.lm_head.weight.data_ptr()
            )

    # Components can be selected without using either preset unchanged.
    custom = DecoderConfig(
        vocab_size=32,
        block_size=16,
        d_model=32,
        num_layers=1,
        num_heads=4,
        num_kv_heads=1,
        d_ff=64,
        normalization="layernorm",
        position_encoding="rope",
        feed_forward="swiglu",
        attention_backend="manual",
        dropout=0.0,
    )
    custom_model = DecoderLanguageModel(custom)
    assert isinstance(custom_model.layers[0].attention_norm, LayerNorm)
    assert isinstance(custom_model.layers[0].feed_forward, SwiGLU)
    assert_causal(custom_model)
    assert_cache_equivalence(custom_model)
    assert isinstance(build_small("rope_gqa").layers[0].attention_norm, RMSNorm)
    assert isinstance(
        build_small("learned_mha").layers[0].feed_forward, ReLUFeedForward
    )

    assert_encoder_decoder()
    assert_seq2seq_training()

    print("Smoke test passed for decoder-only and encoder-decoder compositions.")


if __name__ == "__main__":
    main()
