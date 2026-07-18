"""Character tokenizer, Tiny Shakespeare download, and batch sampling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

import torch


TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "master/data/tinyshakespeare/input.txt"
)


@dataclass(frozen=True)
class CharacterTokenizer:
    """A deterministic character-level tokenizer."""

    stoi: dict[str, int]
    itos: dict[int, str]

    @classmethod
    def from_text(cls, text: str) -> "CharacterTokenizer":
        if not text:
            raise ValueError("Cannot build a tokenizer from empty text")
        characters = sorted(set(text))
        stoi = {character: index for index, character in enumerate(characters)}
        itos = {index: character for character, index in stoi.items()}
        return cls(stoi=stoi, itos=itos)

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode(self, value: str) -> list[int]:
        unknown = sorted(set(value).difference(self.stoi))
        if unknown:
            characters = ", ".join(repr(character) for character in unknown)
            raise ValueError(f"Prompt contains characters outside the vocabulary: {characters}")
        return [self.stoi[character] for character in value]

    def decode(self, token_ids: list[int]) -> str:
        try:
            return "".join(self.itos[index] for index in token_ids)
        except KeyError as error:
            raise ValueError(f"Unknown token ID: {error.args[0]}") from error

    def state_dict(self) -> dict[str, dict]:
        return {"stoi": self.stoi, "itos": self.itos}

    @classmethod
    def from_state_dict(cls, state: dict) -> "CharacterTokenizer":
        stoi = {str(character): int(index) for character, index in state["stoi"].items()}
        itos = {int(index): str(character) for index, character in state["itos"].items()}
        return cls(stoi=stoi, itos=itos)


class CharacterDataModule:
    """Store train/validation token tensors and create random next-token batches."""

    def __init__(
        self,
        text: str,
        tokenizer: CharacterTokenizer,
        train_fraction: float = 0.9,
    ) -> None:
        if not 0.0 < train_fraction < 1.0:
            raise ValueError("train_fraction must be between 0 and 1")

        encoded = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        split_index = int(train_fraction * len(encoded))
        self.train_data = encoded[:split_index]
        self.val_data = encoded[split_index:]
        self.tokenizer = tokenizer
        self.text_length = len(text)

    def get_batch(
        self,
        split: str,
        batch_size: int,
        block_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'")

        source = self.train_data if split == "train" else self.val_data
        if len(source) <= block_size:
            raise ValueError(
                f"The {split} split has {len(source)} tokens, but block_size is "
                f"{block_size}. Use a longer dataset or a smaller block size."
            )

        starts = torch.randint(
            low=0,
            high=len(source) - block_size,
            size=(batch_size,),
        )
        inputs = torch.stack(
            [source[start : start + block_size] for start in starts]
        )
        targets = torch.stack(
            [source[start + 1 : start + block_size + 1] for start in starts]
        )
        return inputs.to(device), targets.to(device)


def download_tiny_shakespeare(data_path: Path) -> Path:
    """Download Tiny Shakespeare unless the target file already exists."""
    data_path = data_path.expanduser().resolve()
    data_path.parent.mkdir(parents=True, exist_ok=True)
    if not data_path.exists():
        print(f"Downloading Tiny Shakespeare to {data_path} ...")
        urlretrieve(TINY_SHAKESPEARE_URL, data_path)
    return data_path


def load_character_data(
    data_path: Path,
    download: bool = True,
) -> CharacterDataModule:
    """Load a UTF-8 text file and build its tokenizer and dataset splits."""
    data_path = data_path.expanduser()
    if download:
        data_path = download_tiny_shakespeare(data_path)
    elif not data_path.exists():
        raise FileNotFoundError(data_path)

    text = data_path.read_text(encoding="utf-8")
    tokenizer = CharacterTokenizer.from_text(text)
    return CharacterDataModule(text=text, tokenizer=tokenizer)
