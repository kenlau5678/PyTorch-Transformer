"""Training, evaluation, scheduling, and checkpoint utilities."""

from __future__ import annotations

import math
from contextlib import nullcontext
from pathlib import Path
from typing import ContextManager

import torch

from transformer.config import DecoderConfig, TrainingConfig
from transformer.data import CharacterDataModule
from transformer.model import DecoderLanguageModel


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if requested == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested but is not available")
    return torch.device(requested)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_optimizer(
    model: DecoderLanguageModel,
    config: TrainingConfig,
) -> torch.optim.AdamW:
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for parameter in model.parameters():
        (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": config.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
        betas=(0.9, 0.95),
    )


def learning_rate_for_step(step: int, config: TrainingConfig) -> float:
    if config.warmup_iters > 0 and step < config.warmup_iters:
        return config.learning_rate * (step + 1) / config.warmup_iters
    decay_steps = max(1, config.max_iters - config.warmup_iters - 1)
    progress = min(1.0, (step - config.warmup_iters) / decay_steps)
    coefficient = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.min_learning_rate + coefficient * (
        config.learning_rate - config.min_learning_rate
    )


def autocast_context(device: torch.device, enabled: bool) -> ContextManager:
    if not enabled or device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


@torch.no_grad()
def estimate_loss(
    model: DecoderLanguageModel,
    data: CharacterDataModule,
    training_config: TrainingConfig,
    model_config: DecoderConfig,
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


def safe_load_checkpoint(path: Path, device: torch.device) -> dict:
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


def checkpoint_payload(
    model: DecoderLanguageModel,
    optimizer: torch.optim.Optimizer,
    model_config: DecoderConfig,
    training_config: TrainingConfig,
    data: CharacterDataModule,
    history: list[dict[str, float | int]],
    completed_steps: int,
) -> dict:
    payload = {
        "format_version": 3,
        "architecture": "decoder_lm",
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
