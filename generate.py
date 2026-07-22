"""Generate text from any unified decoder checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from transformer.config import DecoderConfig
from transformer.data import CharacterTokenizer
from transformer.model import DecoderLanguageModel
from transformer.training import resolve_device, safe_load_checkpoint, set_seed


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate from a decoder checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "decoder_lm.pt",
    )
    parser.add_argument("--prompt", default="ROMEO:")
    parser.add_argument("--max-new-tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--kv-cache", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.prompt:
        raise ValueError("--prompt cannot be empty for a character tokenizer")
    device = resolve_device(args.device)
    set_seed(args.seed)
    checkpoint = safe_load_checkpoint(args.checkpoint, device)
    if checkpoint.get("architecture") != "decoder_lm":
        raise ValueError("Checkpoint was not created by the unified train.py")

    config = DecoderConfig(**checkpoint["model_config"])
    model = DecoderLanguageModel(config).to(device)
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
    generated = model.generate(
        context,
        args.max_new_tokens,
        temperature=args.temperature,
        top_k=None if args.top_k == 0 else args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        use_kv_cache=args.kv_cache,
    )
    print(tokenizer.decode(generated[0].tolist()))


if __name__ == "__main__":
    main()
