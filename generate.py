"""Generate text from a checkpoint created by train.py or the notebook."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from config import ModelConfig
from data import CharacterTokenizer
from model import build_gpt
from train import PROJECT_ROOT, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text from a GPT checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "tiny_gpt.pt",
    )
    parser.add_argument("--prompt", default="ROMEO:")
    parser.add_argument("--max-new-tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument(
        "--top-k",
        type=int,
        default=40,
        help="Use 0 to disable top-k filtering.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
    )
    return parser.parse_args()


def load_checkpoint(path: Path, device: torch.device) -> dict:
    """Load trusted local checkpoint data across supported PyTorch versions."""
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, device)

    model_config = ModelConfig(**checkpoint["config"])
    model_config.validate()
    model = build_gpt(**model_config.to_dict()).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    tokenizer = CharacterTokenizer.from_state_dict(
        {"stoi": checkpoint["stoi"], "itos": checkpoint["itos"]}
    )
    context = torch.tensor(
        [tokenizer.encode(args.prompt)],
        dtype=torch.long,
        device=device,
    )
    generated_tokens = model.generate(
        context,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=None if args.top_k <= 0 else args.top_k,
    )
    print(tokenizer.decode(generated_tokens[0].tolist()))


if __name__ == "__main__":
    main()
