"""Fast checks for component combinations, causality, and generation."""

import torch

from transformer.config import DecoderConfig, preset_config
from transformer.model import DecoderLanguageModel
from transformer.modules import LayerNorm, RMSNorm, ReLUFeedForward, SwiGLU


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

    print("Smoke test passed for learned MHA, RoPE GQA, and a custom composition.")


if __name__ == "__main__":
    main()
