"""Fast model-only checks that do not download data or train a model."""

import torch

from model import build_gpt


def main() -> None:
    torch.manual_seed(1337)
    batch_size = 2
    block_size = 16
    vocab_size = 65

    model = build_gpt(
        vocab_size=vocab_size,
        block_size=block_size,
        d_model=32,
        num_layers=2,
        num_heads=4,
        dropout=0.0,
        d_ff=64,
    )
    token_ids = torch.randint(0, vocab_size, (batch_size, block_size))
    targets = torch.randint(0, vocab_size, (batch_size, block_size))
    logits, loss = model(token_ids, targets)

    assert logits.shape == (batch_size, block_size, vocab_size)
    assert loss is not None and torch.isfinite(loss)

    original = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    modified = torch.tensor([[1, 2, 3, 4, 20, 21, 22, 23]])
    model.eval()
    with torch.no_grad():
        logits_original, _ = model(original)
        logits_modified, _ = model(modified)
    assert torch.allclose(
        logits_original[:, :4], logits_modified[:, :4], atol=1e-5
    )

    generated = model.generate(
        original[:, :2],
        max_new_tokens=4,
        temperature=1.0,
        top_k=10,
    )
    assert generated.shape == (1, 6)

    print("Smoke test passed.")
    print(f"Logits shape: {tuple(logits.shape)}")
    print(f"Loss: {loss.item():.4f}")


if __name__ == "__main__":
    main()
