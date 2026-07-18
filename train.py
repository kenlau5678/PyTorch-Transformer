"""Train the decoder-only Transformer on a local text dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from config import ModelConfig, TrainingConfig
from data import CharacterDataModule, load_character_data
from model import GPTLanguageModel, build_gpt


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a character-level decoder-only Transformer."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "input.txt",
        help="UTF-8 training text. Tiny Shakespeare is downloaded here by default.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "tiny_gpt.pt",
        help="Output checkpoint path.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Do not download Tiny Shakespeare when --data-path is missing.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="Training device. 'auto' prefers CUDA, then MPS, then CPU.",
    )

    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--max-iters", type=int, default=15_000)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1337)

    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--d-ff", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--prompt", default="ROMEO:")
    parser.add_argument("--generate-tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument(
        "--top-k",
        type=int,
        default=40,
        help="Top-k sampling size. Use 0 to disable top-k filtering.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Use a tiny model and two iterations to verify the local setup.",
    )
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    """Resolve and validate a requested PyTorch device."""
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False")
    if requested == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested, but it is not available")
    return torch.device(requested)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_smoke_test_defaults(args: argparse.Namespace) -> None:
    """Replace expensive defaults with a quick end-to-end configuration."""
    if not args.smoke_test:
        return
    args.batch_size = 4
    args.block_size = 32
    args.max_iters = 2
    args.eval_interval = 1
    args.eval_iters = 2
    args.d_model = 64
    args.num_heads = 4
    args.num_layers = 2
    args.d_ff = 128
    args.generate_tokens = 40


def make_model(config: ModelConfig, device: torch.device) -> GPTLanguageModel:
    config.validate()
    return build_gpt(**config.to_dict()).to(device)


@torch.no_grad()
def estimate_loss(
    model: GPTLanguageModel,
    data: CharacterDataModule,
    training_config: TrainingConfig,
    model_config: ModelConfig,
    device: torch.device,
) -> dict[str, float]:
    """Estimate average training and validation loss."""
    results: dict[str, float] = {}
    model.eval()
    for split in ("train", "val"):
        losses = torch.zeros(training_config.eval_iters)
        for index in range(training_config.eval_iters):
            inputs, targets = data.get_batch(
                split=split,
                batch_size=training_config.batch_size,
                block_size=model_config.block_size,
                device=device,
            )
            _, loss = model(inputs, targets)
            if loss is None:
                raise RuntimeError("Expected a loss when targets are provided")
            losses[index] = loss.item()
        results[split] = losses.mean().item()
    model.train()
    return results


@torch.no_grad()
def verify_causal_mask(
    model: GPTLanguageModel,
    config: ModelConfig,
    device: torch.device,
) -> None:
    """Verify that changing future tokens does not change earlier logits."""
    sequence_length = min(8, config.block_size)
    prefix_length = max(1, sequence_length // 2)
    original = torch.randint(
        0,
        config.vocab_size,
        (1, sequence_length),
        device=device,
    )
    modified = original.clone()
    modified[:, prefix_length:] = (
        modified[:, prefix_length:] + 1
    ) % config.vocab_size

    model.eval()
    logits_original, _ = model(original)
    logits_modified, _ = model(modified)
    if not torch.allclose(
        logits_original[:, :prefix_length],
        logits_modified[:, :prefix_length],
        atol=1e-5,
    ):
        raise AssertionError("Causal-mask test failed")
    model.train()


def save_checkpoint(
    path: Path,
    model: GPTLanguageModel,
    optimizer: torch.optim.Optimizer,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    data: CharacterDataModule,
    training_history: list[dict[str, float | int]],
) -> None:
    """Save a checkpoint compatible with both local scripts and the notebook."""
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": model_config.to_dict(),
            "training_config": training_config.to_dict(),
            "stoi": data.tokenizer.stoi,
            "itos": data.tokenizer.itos,
            "training_history": training_history,
        },
        path,
    )
    print(f"Checkpoint saved to: {path}")


def generate_sample(
    model: GPTLanguageModel,
    data: CharacterDataModule,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    device: torch.device,
) -> str:
    """Generate and decode a text sample from the trained model."""
    context = torch.tensor(
        [data.tokenizer.encode(prompt)],
        dtype=torch.long,
        device=device,
    )
    generated_tokens = model.generate(
        context,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=None if top_k <= 0 else top_k,
    )
    return data.tokenizer.decode(generated_tokens[0].tolist())


def main() -> None:
    args = parse_args()
    apply_smoke_test_defaults(args)

    device = resolve_device(args.device)
    set_seed(args.seed)
    data = load_character_data(
        data_path=args.data_path,
        download=not args.no_download,
    )

    model_config = ModelConfig(
        vocab_size=data.tokenizer.vocab_size,
        block_size=args.block_size,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        d_ff=args.d_ff,
    )
    training_config = TrainingConfig(
        batch_size=args.batch_size,
        max_iters=args.max_iters,
        eval_interval=args.eval_interval,
        eval_iters=args.eval_iters,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        seed=args.seed,
    )
    model_config.validate()
    training_config.validate()

    model = make_model(model_config, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    sample_inputs, sample_targets = data.get_batch(
        split="train",
        batch_size=training_config.batch_size,
        block_size=model_config.block_size,
        device=device,
    )
    sample_logits, initial_loss = model(sample_inputs, sample_targets)
    expected_shape = (
        training_config.batch_size,
        model_config.block_size,
        model_config.vocab_size,
    )
    if sample_logits.shape != expected_shape:
        raise AssertionError(
            f"Expected logits shape {expected_shape}, got {tuple(sample_logits.shape)}"
        )
    if initial_loss is None or not torch.isfinite(initial_loss):
        raise AssertionError("Initial loss must be finite")
    verify_causal_mask(model, model_config, device)

    print(f"PyTorch version: {torch.__version__}")
    print(f"Device: {device}")
    print(f"Dataset characters: {data.text_length:,}")
    print(f"Vocabulary size: {data.tokenizer.vocab_size}")
    print(f"Model parameters: {parameter_count:,} ({parameter_count / 1e6:.3f}M)")
    print(f"Initial loss: {initial_loss.item():.4f}")
    print("Forward pass and causal-mask tests passed.")

    training_history: list[dict[str, float | int]] = []
    for step in range(training_config.max_iters):
        if (
            step % training_config.eval_interval == 0
            or step == training_config.max_iters - 1
        ):
            losses = estimate_loss(
                model=model,
                data=data,
                training_config=training_config,
                model_config=model_config,
                device=device,
            )
            training_history.append({"step": step, **losses})
            print(
                f"step {step:5d} | "
                f"train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f}"
            )

        inputs, targets = data.get_batch(
            split="train",
            batch_size=training_config.batch_size,
            block_size=model_config.block_size,
            device=device,
        )
        _, loss = model(inputs, targets)
        if loss is None:
            raise RuntimeError("Expected a loss when targets are provided")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), training_config.grad_clip
        )
        optimizer.step()

    print("Training complete.")
    save_checkpoint(
        path=args.checkpoint,
        model=model,
        optimizer=optimizer,
        model_config=model_config,
        training_config=training_config,
        data=data,
        training_history=training_history,
    )

    if args.generate_tokens > 0:
        generated_text = generate_sample(
            model=model,
            data=data,
            prompt=args.prompt,
            max_new_tokens=args.generate_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            device=device,
        )
        print("\n--- Generated text ---\n")
        print(generated_text)


if __name__ == "__main__":
    main()
