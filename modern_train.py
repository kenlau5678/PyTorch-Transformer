"""Train the optional modern LLM implementation on character-level text."""

from __future__ import annotations

import argparse
import math
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import ContextManager

import torch

from data import CharacterDataModule, load_character_data
from modern_model import ModernGPT, ModernModelConfig
from train import PROJECT_ROOT, resolve_device, set_seed


@dataclass(frozen=True)
class ModernTrainingConfig:
    """Optimization settings, including a warmup/cosine schedule."""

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
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.max_iters <= 0:
            raise ValueError("max_iters must be positive")
        if self.eval_interval <= 0 or self.eval_iters <= 0:
            raise ValueError("evaluation intervals must be positive")
        if self.learning_rate <= 0 or self.min_learning_rate < 0:
            raise ValueError("learning rates must be non-negative")
        if self.min_learning_rate > self.learning_rate:
            raise ValueError("min_learning_rate cannot exceed learning_rate")
        if not 0 <= self.warmup_iters < self.max_iters:
            raise ValueError("warmup_iters must be in [0, max_iters)")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        if self.grad_clip <= 0:
            raise ValueError("grad_clip must be positive")

    def to_dict(self) -> dict[str, int | float | bool]:
        return asdict(self)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the modern RoPE/RMSNorm/SwiGLU Transformer."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "input.txt",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "modern_gpt.pt",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="Resume model, optimizer, history, and RNG state from a checkpoint.",
    )
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
    )

    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--max-iters", type=int, default=15_000)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--warmup-iters", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use CUDA BF16/FP16 automatic mixed precision when available.",
    )

    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--num-kv-heads", type=int, default=2)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--d-ff", type=int)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--rope-base", type=float, default=10_000.0)
    parser.add_argument("--rms-norm-eps", type=float, default=1e-5)
    parser.add_argument(
        "--tie-embeddings",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    parser.add_argument("--prompt", default="ROMEO:")
    parser.add_argument("--generate-tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def apply_smoke_test_defaults(args: argparse.Namespace) -> None:
    if not args.smoke_test:
        return
    args.batch_size = 4
    args.block_size = 32
    args.max_iters = 2
    args.eval_interval = 1
    args.eval_iters = 2
    args.warmup_iters = 1
    args.d_model = 64
    args.num_heads = 4
    args.num_kv_heads = 2
    args.num_layers = 2
    args.d_ff = 128
    args.generate_tokens = 40


def safe_load_checkpoint(path: Path, device: torch.device) -> dict:
    """Load tensor-and-primitive checkpoints without arbitrary pickle objects."""
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a dictionary")
    return checkpoint


def configure_optimizer(
    model: ModernGPT,
    learning_rate: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """Exclude one-dimensional norm and bias parameters from weight decay."""
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for parameter in model.parameters():
        (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=learning_rate,
        betas=(0.9, 0.95),
    )


def learning_rate_for_step(step: int, config: ModernTrainingConfig) -> float:
    """Linear warmup followed by cosine decay."""
    if config.warmup_iters > 0 and step < config.warmup_iters:
        return config.learning_rate * (step + 1) / config.warmup_iters
    decay_steps = max(1, config.max_iters - config.warmup_iters - 1)
    progress = min(1.0, (step - config.warmup_iters) / decay_steps)
    coefficient = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.min_learning_rate + coefficient * (
        config.learning_rate - config.min_learning_rate
    )


def autocast_context(
    device: torch.device,
    enabled: bool,
) -> ContextManager:
    if not enabled or device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


@torch.no_grad()
def estimate_loss(
    model: ModernGPT,
    data: CharacterDataModule,
    training_config: ModernTrainingConfig,
    model_config: ModernModelConfig,
    device: torch.device,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    results: dict[str, float] = {}
    try:
        for split in ("train", "val"):
            losses = torch.zeros(training_config.eval_iters)
            for index in range(training_config.eval_iters):
                inputs, targets = data.get_batch(
                    split,
                    training_config.batch_size,
                    model_config.block_size,
                    device,
                )
                with autocast_context(device, training_config.amp):
                    _, loss, _ = model(inputs, targets)
                if loss is None:
                    raise RuntimeError("Expected evaluation loss")
                losses[index] = loss.item()
            results[split] = losses.mean().item()
    finally:
        model.train(was_training)
    return results


def checkpoint_payload(
    model: ModernGPT,
    optimizer: torch.optim.Optimizer,
    model_config: ModernModelConfig,
    training_config: ModernTrainingConfig,
    data: CharacterDataModule,
    history: list[dict[str, float | int]],
    completed_steps: int,
) -> dict:
    payload = {
        "format_version": 2,
        "architecture": "modern_gpt",
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_config": model_config.to_dict(),
        "training_config": training_config.to_dict(),
        "stoi": data.tokenizer.stoi,
        "itos": data.tokenizer.itos,
        "training_history": history,
        "completed_steps": completed_steps,
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return payload


def save_checkpoint_atomic(path: Path, payload: dict) -> None:
    """Write a checkpoint atomically so interruptions do not corrupt it."""
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.stem + ".tmp" + path.suffix)
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def restore_rng_state(checkpoint: dict) -> None:
    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    if torch.cuda.is_available() and "cuda_rng_state_all" in checkpoint:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])


def main() -> None:
    args = parse_args()
    apply_smoke_test_defaults(args)
    device = resolve_device(args.device)
    set_seed(args.seed)

    data = load_character_data(args.data_path, download=not args.no_download)
    training_config = ModernTrainingConfig(
        batch_size=args.batch_size,
        max_iters=args.max_iters,
        eval_interval=args.eval_interval,
        eval_iters=args.eval_iters,
        learning_rate=args.learning_rate,
        min_learning_rate=args.min_learning_rate,
        warmup_iters=args.warmup_iters,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        seed=args.seed,
        amp=args.amp,
    )
    training_config.validate()

    resume_checkpoint = None
    if args.resume is not None:
        resume_checkpoint = safe_load_checkpoint(args.resume, device)
        if resume_checkpoint.get("architecture") != "modern_gpt":
            raise ValueError("--resume requires a modern_gpt checkpoint")
        model_config = ModernModelConfig(**resume_checkpoint["model_config"])
    else:
        model_config = ModernModelConfig(
            vocab_size=data.tokenizer.vocab_size,
            block_size=args.block_size,
            d_model=args.d_model,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            num_kv_heads=args.num_kv_heads,
            d_ff=args.d_ff,
            dropout=args.dropout,
            rope_base=args.rope_base,
            rms_norm_eps=args.rms_norm_eps,
            tie_embeddings=args.tie_embeddings,
        )
    model_config.validate()
    if model_config.vocab_size != data.tokenizer.vocab_size:
        raise ValueError("Dataset vocabulary size differs from the checkpoint")
    if (
        resume_checkpoint is not None
        and resume_checkpoint["stoi"] != data.tokenizer.stoi
    ):
        raise ValueError("Dataset vocabulary differs from the resume checkpoint")

    model = ModernGPT(model_config).to(device)
    optimizer = configure_optimizer(
        model,
        training_config.learning_rate,
        training_config.weight_decay,
    )
    history: list[dict[str, float | int]] = []
    start_step = 0
    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state_dict"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        history = list(resume_checkpoint.get("training_history", []))
        start_step = int(resume_checkpoint.get("completed_steps", 0))
        restore_rng_state(resume_checkpoint)
        print(f"Resuming after {start_step:,} completed steps")
    if start_step >= training_config.max_iters:
        raise ValueError("Checkpoint has already reached --max-iters")

    amp_enabled = training_config.amp and device.type == "cuda"
    use_scaler = amp_enabled and not torch.cuda.is_bf16_supported()
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    except (AttributeError, TypeError):
        # PyTorch 2.1 exposes GradScaler through torch.cuda.amp.
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    best_validation_loss = min(
        (float(item["val"]) for item in history if "val" in item),
        default=float("inf"),
    )

    print(f"PyTorch version: {torch.__version__}")
    print(f"Device: {device}")
    print(f"Vocabulary size: {data.tokenizer.vocab_size}")
    print(f"Model parameters: {parameter_count:,} ({parameter_count / 1e6:.3f}M)")
    print(
        f"Attention heads: {model_config.num_heads} query / "
        f"{model_config.num_kv_heads} key-value"
    )

    model.train()
    for step in range(start_step, training_config.max_iters):
        learning_rate = learning_rate_for_step(step, training_config)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        inputs, targets = data.get_batch(
            "train",
            training_config.batch_size,
            model_config.block_size,
            device,
        )
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, amp_enabled):
            _, loss, _ = model(inputs, targets)
        if loss is None:
            raise RuntimeError("Expected training loss")

        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), training_config.grad_clip
            )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), training_config.grad_clip
            )
            optimizer.step()

        completed_steps = step + 1
        should_evaluate = (
            completed_steps % training_config.eval_interval == 0
            or completed_steps == training_config.max_iters
        )
        if not should_evaluate:
            continue

        losses = estimate_loss(
            model,
            data,
            training_config,
            model_config,
            device,
        )
        history.append(
            {
                "step": completed_steps,
                "train": losses["train"],
                "val": losses["val"],
                "learning_rate": learning_rate,
            }
        )
        print(
            f"step {completed_steps:5d} | lr {learning_rate:.2e} | "
            f"train {losses['train']:.4f} | val {losses['val']:.4f}"
        )
        payload = checkpoint_payload(
            model,
            optimizer,
            model_config,
            training_config,
            data,
            history,
            completed_steps,
        )
        save_checkpoint_atomic(args.checkpoint, payload)
        if losses["val"] < best_validation_loss:
            best_validation_loss = losses["val"]
            best_path = args.checkpoint.with_name(
                args.checkpoint.stem + ".best" + args.checkpoint.suffix
            )
            save_checkpoint_atomic(best_path, payload)

    print(f"Training complete. Checkpoint: {args.checkpoint.resolve()}")
    if args.generate_tokens > 0:
        context = torch.tensor(
            [data.tokenizer.encode(args.prompt)],
            dtype=torch.long,
            device=device,
        )
        generated = model.generate(
            context,
            args.generate_tokens,
            temperature=args.temperature,
            top_k=None if args.top_k == 0 else args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )
        print("\n--- Generated text ---\n")
        print(data.tokenizer.decode(generated[0].tolist()))


if __name__ == "__main__":
    main()
