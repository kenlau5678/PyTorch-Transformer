"""Train a decoder language model assembled from selectable Transformer modules."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from transformer.config import (
    PRESET_NAMES,
    DecoderConfig,
    TrainingConfig,
    preset_config,
)
from transformer.data import CharacterDataModule, load_character_data
from transformer.model import DecoderLanguageModel
from transformer.training import (
    autocast_context,
    checkpoint_payload,
    configure_optimizer,
    estimate_loss,
    learning_rate_for_step,
    resolve_device,
    restore_rng_state,
    safe_load_checkpoint,
    save_checkpoint_atomic,
    set_seed,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compose and train a decoder-only Transformer."
    )
    parser.add_argument("--preset", choices=PRESET_NAMES, default="learned_mha")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "input.txt",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "decoder_lm.pt",
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )

    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-iters", type=int, default=15_000)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--warmup-iters", type=int)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--block-size", type=int)
    parser.add_argument("--d-model", type=int)
    parser.add_argument("--num-layers", type=int)
    parser.add_argument("--num-heads", type=int)
    parser.add_argument("--num-kv-heads", type=int)
    parser.add_argument("--d-ff", type=int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--normalization", choices=("layernorm", "rmsnorm"))
    parser.add_argument("--position-encoding", choices=("learned", "rope"))
    parser.add_argument("--feed-forward", choices=("relu", "swiglu"))
    parser.add_argument("--attention-backend", choices=("manual", "sdpa"))
    parser.add_argument(
        "--tie-embeddings",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--scale-embeddings",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--initialization", choices=("xavier", "normal"))
    parser.add_argument("--rope-base", type=float)
    parser.add_argument("--norm-eps", type=float)

    parser.add_argument("--prompt", default="ROMEO:")
    parser.add_argument("--generate-tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def model_overrides(args: argparse.Namespace) -> dict:
    names = (
        "block_size",
        "d_model",
        "num_layers",
        "num_heads",
        "num_kv_heads",
        "d_ff",
        "dropout",
        "normalization",
        "position_encoding",
        "feed_forward",
        "attention_backend",
        "tie_embeddings",
        "scale_embeddings",
        "initialization",
        "rope_base",
        "norm_eps",
    )
    return {
        name: getattr(args, name) for name in names if getattr(args, name) is not None
    }


def apply_smoke_test_defaults(args: argparse.Namespace) -> None:
    if not args.smoke_test:
        return
    args.batch_size = 4
    args.max_iters = 2
    args.eval_interval = 1
    args.eval_iters = 2
    args.warmup_iters = 1
    args.block_size = 32
    args.d_model = 64
    args.num_layers = 2
    args.num_heads = 4
    args.num_kv_heads = 2 if args.preset == "rope_gqa" else 4
    args.d_ff = 128
    args.generate_tokens = 40


def build_training_config(args: argparse.Namespace) -> TrainingConfig:
    warmup_iters = args.warmup_iters
    if warmup_iters is None:
        warmup_iters = min(500, max(0, args.max_iters // 10))
    config = TrainingConfig(
        batch_size=args.batch_size,
        max_iters=args.max_iters,
        eval_interval=args.eval_interval,
        eval_iters=args.eval_iters,
        learning_rate=args.learning_rate,
        min_learning_rate=args.min_learning_rate,
        warmup_iters=warmup_iters,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        seed=args.seed,
        amp=args.amp,
    )
    config.validate()
    return config


def print_configuration(
    model_config: DecoderConfig,
    model: DecoderLanguageModel,
    device: torch.device,
) -> None:
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"PyTorch version: {torch.__version__}")
    print(f"Device: {device}")
    print(f"Parameters: {parameter_count:,} ({parameter_count / 1e6:.3f}M)")
    print(
        "Components: "
        f"{model_config.position_encoding} positions | "
        f"{model_config.normalization} | "
        f"{model_config.feed_forward} FFN | "
        f"{model_config.attention_backend} attention | "
        f"{model_config.num_heads}Q/{model_config.num_kv_heads}KV heads"
    )


def main() -> None:
    args = parse_args()
    apply_smoke_test_defaults(args)
    device = resolve_device(args.device)
    set_seed(args.seed)
    data = load_character_data(args.data_path, download=not args.no_download)
    training_config = build_training_config(args)

    checkpoint = None
    if args.resume is not None:
        checkpoint = safe_load_checkpoint(args.resume, device)
        if checkpoint.get("architecture") != "decoder_lm":
            raise ValueError("--resume requires a unified decoder_lm checkpoint")
        model_config = DecoderConfig(**checkpoint["model_config"])
    else:
        model_config = preset_config(
            args.preset,
            data.tokenizer.vocab_size,
            **model_overrides(args),
        )
    model_config.validate()
    if model_config.vocab_size != data.tokenizer.vocab_size:
        raise ValueError("Dataset vocabulary size differs from the checkpoint")
    if checkpoint is not None and checkpoint["stoi"] != data.tokenizer.stoi:
        raise ValueError("Dataset vocabulary differs from the resume checkpoint")

    model = DecoderLanguageModel(model_config).to(device)
    optimizer = configure_optimizer(model, training_config)
    history: list[dict[str, float | int]] = []
    start_step = 0
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        history = list(checkpoint.get("training_history", []))
        start_step = int(checkpoint.get("completed_steps", 0))
        restore_rng_state(checkpoint)
        print(f"Resuming after {start_step:,} completed steps")
    if start_step >= training_config.max_iters:
        raise ValueError("Checkpoint has already reached --max-iters")

    amp_enabled = training_config.amp and device.type == "cuda"
    use_scaler = amp_enabled and not torch.cuda.is_bf16_supported()
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    best_validation_loss = min(
        (float(item["val"]) for item in history if "val" in item),
        default=float("inf"),
    )
    print_configuration(model_config, model, device)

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
        if not (
            completed_steps % training_config.eval_interval == 0
            or completed_steps == training_config.max_iters
        ):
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
