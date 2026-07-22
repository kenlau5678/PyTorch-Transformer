"""Translate one sentence with a saved encoder-decoder checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from examples.translation.data import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    WordTokenizer,
)
from transformer.config import Seq2SeqConfig
from transformer.seq2seq import EncoderDecoderTransformer
from transformer.training import resolve_device, safe_load_checkpoint


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def configure_console_encoding() -> None:
    """Keep French translations printable in Windows PowerShell."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Translate a source sentence.")
    parser.add_argument("text")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "translation.pt",
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    return parser.parse_args()


def main() -> None:
    configure_console_encoding()
    args = parse_args()
    device = resolve_device(args.device)
    checkpoint = safe_load_checkpoint(args.checkpoint, device)
    if checkpoint.get("architecture") != "encoder_decoder_transformer":
        raise ValueError("Checkpoint is not an encoder-decoder model")
    config = Seq2SeqConfig(**checkpoint["model_config"])
    model = EncoderDecoderTransformer(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    source_tokenizer = WordTokenizer.from_state_dict(checkpoint["source_tokenizer"])
    target_tokenizer = WordTokenizer.from_state_dict(checkpoint["target_tokenizer"])
    source_ids = torch.tensor(
        [source_tokenizer.encode(args.text, config.max_source_length)],
        dtype=torch.long,
        device=device,
    )
    generated = model.generate(
        source_ids,
        bos_token_id=BOS_TOKEN_ID,
        eos_token_id=EOS_TOKEN_ID,
        max_new_tokens=config.max_target_length - 1,
    )
    print(target_tokenizer.decode(generated[0].tolist()))


if __name__ == "__main__":
    main()
