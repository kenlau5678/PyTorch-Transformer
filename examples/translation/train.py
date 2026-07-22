"""Train the encoder-decoder Transformer on parallel translation pairs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from examples.translation.data import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    WordTokenizer,
    build_tokenizers,
    load_parallel_pairs,
    make_translation_batch,
    split_pairs,
)
from transformer.config import Seq2SeqConfig, TrainingConfig
from transformer.seq2seq import EncoderDecoderTransformer
from transformer.training import (
    autocast_context,
    configure_optimizer,
    learning_rate_for_step,
    resolve_device,
    restore_rng_state,
    safe_load_checkpoint,
    save_checkpoint_atomic,
    set_seed,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def configure_console_encoding() -> None:
    """Keep French sample output printable in Windows PowerShell."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an encoder-decoder Transformer for translation."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        help="UTF-8 TSV file containing source<TAB>target pairs.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "translation.pt",
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-iters", type=int, default=2_000)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--warmup-iters", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--max-source-length", type=int, default=32)
    parser.add_argument("--max-target-length", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-encoder-layers", type=int, default=2)
    parser.add_argument("--num-decoder-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-kv-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--normalization", choices=("layernorm", "rmsnorm"), default="layernorm"
    )
    parser.add_argument(
        "--position-encoding", choices=("learned", "rope"), default="learned"
    )
    parser.add_argument("--feed-forward", choices=("relu", "swiglu"), default="relu")
    parser.add_argument(
        "--attention-backend", choices=("manual", "sdpa"), default="manual"
    )
    parser.add_argument(
        "--tie-target-embeddings",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def apply_smoke_defaults(args: argparse.Namespace) -> None:
    if not args.smoke_test:
        return
    args.batch_size = 8
    args.max_iters = 20
    args.eval_interval = 10
    args.eval_iters = 2
    args.warmup_iters = 2
    args.d_model = 32
    args.num_encoder_layers = 1
    args.num_decoder_layers = 1
    args.num_heads = 4
    args.num_kv_heads = 2
    args.d_ff = 64
    args.dropout = 0.0


@torch.no_grad()
def estimate_translation_loss(
    model: EncoderDecoderTransformer,
    pairs: list[tuple[str, str]],
    source_tokenizer: WordTokenizer,
    target_tokenizer: WordTokenizer,
    model_config: Seq2SeqConfig,
    training_config: TrainingConfig,
    device: torch.device,
) -> float:
    was_training = model.training
    model.eval()
    losses = torch.zeros(training_config.eval_iters)
    try:
        for index in range(training_config.eval_iters):
            batch = make_translation_batch(
                pairs,
                source_tokenizer,
                target_tokenizer,
                training_config.batch_size,
                model_config.max_source_length,
                model_config.max_target_length,
                device,
            )
            with autocast_context(device, training_config.amp):
                _, loss = model(
                    batch.source_ids,
                    batch.target_input_ids,
                    batch.labels,
                    batch.source_padding_mask,
                    batch.target_padding_mask,
                )
            if loss is None:
                raise RuntimeError("Expected translation loss")
            losses[index] = loss.item()
    finally:
        model.train(was_training)
    return losses.mean().item()


@torch.no_grad()
def translate_sentence(
    model: EncoderDecoderTransformer,
    text: str,
    source_tokenizer: WordTokenizer,
    target_tokenizer: WordTokenizer,
    device: torch.device,
) -> str:
    source_ids = torch.tensor(
        [source_tokenizer.encode(text, model.config.max_source_length)],
        dtype=torch.long,
        device=device,
    )
    generated = model.generate(
        source_ids,
        bos_token_id=BOS_TOKEN_ID,
        eos_token_id=EOS_TOKEN_ID,
        max_new_tokens=model.config.max_target_length - 1,
    )
    return target_tokenizer.decode(generated[0].tolist())


def build_checkpoint(
    model: EncoderDecoderTransformer,
    optimizer: torch.optim.Optimizer,
    model_config: Seq2SeqConfig,
    training_config: TrainingConfig,
    source_tokenizer: WordTokenizer,
    target_tokenizer: WordTokenizer,
    history: list[dict[str, float | int]],
    completed_steps: int,
) -> dict:
    payload = {
        "format_version": 1,
        "architecture": "encoder_decoder_transformer",
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_config": model_config.to_dict(),
        "training_config": training_config.to_dict(),
        "source_tokenizer": source_tokenizer.state_dict(),
        "target_tokenizer": target_tokenizer.state_dict(),
        "training_history": history,
        "completed_steps": completed_steps,
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return payload


def main() -> None:
    configure_console_encoding()
    args = parse_args()
    apply_smoke_defaults(args)
    device = resolve_device(args.device)
    set_seed(args.seed)
    pairs = load_parallel_pairs(args.data_path)
    training_pairs, validation_pairs = split_pairs(pairs)

    training_config = TrainingConfig(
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

    checkpoint = None
    if args.resume is not None:
        checkpoint = safe_load_checkpoint(args.resume, device)
        if checkpoint.get("architecture") != "encoder_decoder_transformer":
            raise ValueError("--resume requires a translation checkpoint")
        source_tokenizer = WordTokenizer.from_state_dict(
            checkpoint["source_tokenizer"]
        )
        target_tokenizer = WordTokenizer.from_state_dict(
            checkpoint["target_tokenizer"]
        )
        model_config = Seq2SeqConfig(**checkpoint["model_config"])
    else:
        source_tokenizer, target_tokenizer = build_tokenizers(training_pairs)
        model_config = Seq2SeqConfig(
            source_vocab_size=source_tokenizer.vocab_size,
            target_vocab_size=target_tokenizer.vocab_size,
            max_source_length=args.max_source_length,
            max_target_length=args.max_target_length,
            d_model=args.d_model,
            num_encoder_layers=args.num_encoder_layers,
            num_decoder_layers=args.num_decoder_layers,
            num_heads=args.num_heads,
            num_kv_heads=args.num_kv_heads,
            d_ff=args.d_ff,
            dropout=args.dropout,
            normalization=args.normalization,
            position_encoding=args.position_encoding,
            feed_forward=args.feed_forward,
            attention_backend=args.attention_backend,
            tie_target_embeddings=args.tie_target_embeddings,
            pad_token_id=PAD_TOKEN_ID,
        )
    model_config.validate()
    if model_config.source_vocab_size != source_tokenizer.vocab_size:
        raise ValueError("Source vocabulary size differs from the checkpoint")
    if model_config.target_vocab_size != target_tokenizer.vocab_size:
        raise ValueError("Target vocabulary size differs from the checkpoint")

    model = EncoderDecoderTransformer(model_config).to(device)
    optimizer = configure_optimizer(model, training_config)
    history: list[dict[str, float | int]] = []
    start_step = 0
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        history = list(checkpoint.get("training_history", []))
        start_step = int(checkpoint.get("completed_steps", 0))
        restore_rng_state(checkpoint)
    if start_step >= training_config.max_iters:
        raise ValueError("Checkpoint has already reached --max-iters")
    best_validation_loss = min(
        (float(item["val"]) for item in history if "val" in item),
        default=float("inf"),
    )

    amp_enabled = training_config.amp and device.type == "cuda"
    use_scaler = amp_enabled and not torch.cuda.is_bf16_supported()
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Device: {device}")
    print(f"Parallel pairs: {len(training_pairs)} train / {len(validation_pairs)} val")
    print(
        f"Vocabulary: {source_tokenizer.vocab_size} source / {target_tokenizer.vocab_size} target"
    )
    print(f"Parameters: {parameter_count:,} ({parameter_count / 1e6:.3f}M)")

    for step in range(start_step, training_config.max_iters):
        learning_rate = learning_rate_for_step(step, training_config)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        batch = make_translation_batch(
            training_pairs,
            source_tokenizer,
            target_tokenizer,
            training_config.batch_size,
            model_config.max_source_length,
            model_config.max_target_length,
            device,
        )
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, amp_enabled):
            _, loss = model(
                batch.source_ids,
                batch.target_input_ids,
                batch.labels,
                batch.source_padding_mask,
                batch.target_padding_mask,
            )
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
        validation_loss = estimate_translation_loss(
            model,
            validation_pairs,
            source_tokenizer,
            target_tokenizer,
            model_config,
            training_config,
            device,
        )
        history.append(
            {
                "step": completed_steps,
                "train": loss.item(),
                "val": validation_loss,
                "learning_rate": learning_rate,
            }
        )
        print(
            f"step {completed_steps:5d} | lr {learning_rate:.2e} | "
            f"train {loss.item():.4f} | val {validation_loss:.4f}"
        )
        payload = build_checkpoint(
            model,
            optimizer,
            model_config,
            training_config,
            source_tokenizer,
            target_tokenizer,
            history,
            completed_steps,
        )
        save_checkpoint_atomic(args.checkpoint, payload)
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_path = args.checkpoint.with_name(
                args.checkpoint.stem + ".best" + args.checkpoint.suffix
            )
            save_checkpoint_atomic(best_path, payload)

    print(f"Checkpoint: {args.checkpoint.resolve()}")
    if args.smoke_test:
        print(
            "Note: the 20-step smoke run validates the pipeline; "
            "its translations are not expected to be meaningful."
        )
    for label, sample_pairs in (
        ("Training samples", training_pairs[:3]),
        ("Held-out validation samples", validation_pairs[:3]),
    ):
        print(f"\n--- {label} ---")
        for source, reference in sample_pairs:
            prediction = translate_sentence(
                model,
                source,
                source_tokenizer,
                target_tokenizer,
                device,
            )
            print(f"source:     {source}")
            print(f"reference:  {reference}")
            print(f"prediction: {prediction}\n")


if __name__ == "__main__":
    main()
