"""Fast checks for the optional modern LLM implementation."""

import torch

from modern_model import ModernGPT, ModernModelConfig


def main() -> None:
    torch.manual_seed(1337)
    config = ModernModelConfig(
        vocab_size=32,
        block_size=16,
        d_model=32,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        d_ff=64,
        dropout=0.0,
    )
    model = ModernGPT(config)
    token_ids = torch.randint(0, config.vocab_size, (2, 12))
    targets = torch.randint(0, config.vocab_size, (2, 12))
    logits, loss, cache = model(token_ids, targets)
    assert logits.shape == (2, 12, config.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    assert cache is None

    # Input embedding and vocabulary projection share the same parameter.
    assert model.token_embedding.weight.data_ptr() == model.lm_head.weight.data_ptr()

    # Future tokens must not affect earlier logits.
    model.eval()
    original = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    modified = torch.tensor([[1, 2, 3, 4, 20, 21, 22, 23]])
    with torch.no_grad():
        original_logits, _, _ = model(original)
        modified_logits, _, _ = model(modified)
    assert torch.allclose(
        original_logits[:, :4],
        modified_logits[:, :4],
        atol=1e-5,
    )

    # Incremental KV-cache inference must match a complete forward pass.
    sequence = torch.tensor([[1, 2, 3, 4, 5, 6]])
    with torch.no_grad():
        full_logits, _, _ = model(sequence)
        _, _, past = model(sequence[:, :-1], use_cache=True)
        assert past is not None
        cached_logits, _, updated = model(
            sequence[:, -1:],
            past_key_values=past,
            use_cache=True,
        )
    assert updated is not None
    assert updated[0][0].shape == (1, config.num_kv_heads, 6, 8)
    assert torch.allclose(
        full_logits[:, -1],
        cached_logits[:, -1],
        atol=1e-5,
    )

    # Exercise top-k/top-p sampling and cache rebuild after the context fills.
    generated = model.generate(
        sequence[:, :4],
        max_new_tokens=20,
        temperature=0.9,
        top_k=10,
        top_p=0.9,
        repetition_penalty=1.05,
        use_kv_cache=True,
    )
    assert generated.shape == (1, 24)

    print("Modern smoke test passed.")
    print(f"Logits shape: {tuple(logits.shape)}")
    print(f"Loss: {loss.item():.4f}")


if __name__ == "__main__":
    main()
