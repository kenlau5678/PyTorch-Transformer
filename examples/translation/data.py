"""Word tokenization and parallel-text batching for translation examples."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import torch


SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")
PAD_TOKEN_ID = 0
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2
UNK_TOKEN_ID = 3


TOY_EN_FR_PAIRS = [
    ("hello", "bonjour"),
    ("good morning", "bonjour"),
    ("good evening", "bonsoir"),
    ("good night", "bonne nuit"),
    ("thank you", "merci"),
    ("you are welcome", "de rien"),
    ("yes", "oui"),
    ("no", "non"),
    ("please", "s'il vous plait"),
    ("how are you", "comment allez vous"),
    ("i am fine", "je vais bien"),
    ("what is your name", "comment vous appelez vous"),
    ("my name is alice", "je m'appelle alice"),
    ("i like music", "j'aime la musique"),
    ("i like books", "j'aime les livres"),
    ("i love science", "j'aime la science"),
    ("the cat is small", "le chat est petit"),
    ("the dog is big", "le chien est grand"),
    ("the book is red", "le livre est rouge"),
    ("the house is blue", "la maison est bleue"),
    ("where is the station", "ou est la gare"),
    ("where is the hotel", "ou est l'hotel"),
    ("i need help", "j'ai besoin d'aide"),
    ("i understand", "je comprends"),
    ("i do not understand", "je ne comprends pas"),
    ("see you tomorrow", "a demain"),
    ("see you soon", "a bientot"),
    ("open the door", "ouvrez la porte"),
    ("close the window", "fermez la fenetre"),
    ("this is a test", "ceci est un test"),
]


def tokenize_words(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text.lower(), flags=re.UNICODE)


@dataclass(frozen=True)
class WordTokenizer:
    stoi: dict[str, int]
    itos: dict[int, str]

    @classmethod
    def from_sentences(cls, sentences: list[str]) -> "WordTokenizer":
        vocabulary = sorted(
            {token for text in sentences for token in tokenize_words(text)}
        )
        tokens = list(SPECIAL_TOKENS) + vocabulary
        stoi = {token: index for index, token in enumerate(tokens)}
        return cls(stoi=stoi, itos={index: token for token, index in stoi.items()})

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode(self, text: str, max_length: int) -> list[int]:
        if max_length < 2:
            raise ValueError("max_length must leave room for BOS and EOS")
        tokens = tokenize_words(text)[: max_length - 2]
        ids = [self.stoi.get(token, UNK_TOKEN_ID) for token in tokens]
        return [BOS_TOKEN_ID, *ids, EOS_TOKEN_ID]

    def decode(self, token_ids: list[int]) -> str:
        tokens: list[str] = []
        for token_id in token_ids:
            if token_id == EOS_TOKEN_ID:
                break
            if token_id in {PAD_TOKEN_ID, BOS_TOKEN_ID}:
                continue
            tokens.append(self.itos.get(token_id, "<unk>"))
        text = " ".join(tokens)
        text = re.sub(r"\s+([?.!,;:'])", r"\1", text)
        return re.sub(r"'\s+", "'", text)

    def state_dict(self) -> dict:
        return {"stoi": self.stoi, "itos": self.itos}

    @classmethod
    def from_state_dict(cls, state: dict) -> "WordTokenizer":
        return cls(
            stoi={str(token): int(index) for token, index in state["stoi"].items()},
            itos={int(index): str(token) for index, token in state["itos"].items()},
        )


@dataclass(frozen=True)
class TranslationBatch:
    source_ids: torch.Tensor
    target_input_ids: torch.Tensor
    labels: torch.Tensor
    source_padding_mask: torch.Tensor
    target_padding_mask: torch.Tensor


def load_parallel_pairs(path: Path | None) -> list[tuple[str, str]]:
    if path is None:
        return list(TOY_EN_FR_PAIRS)
    pairs: list[tuple[str, str]] = []
    for line_number, line in enumerate(
        path.expanduser().read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        columns = line.split("\t")
        if len(columns) != 2:
            raise ValueError(f"Line {line_number} must contain source<TAB>target")
        pairs.append((columns[0].strip(), columns[1].strip()))
    if not pairs:
        raise ValueError("Parallel corpus is empty")
    return pairs


def build_tokenizers(
    pairs: list[tuple[str, str]],
) -> tuple[WordTokenizer, WordTokenizer]:
    return (
        WordTokenizer.from_sentences([source for source, _ in pairs]),
        WordTokenizer.from_sentences([target for _, target in pairs]),
    )


def split_pairs(
    pairs: list[tuple[str, str]],
    validation_fraction: float = 0.2,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    if len(pairs) < 2:
        raise ValueError("At least two translation pairs are required")
    validation_size = max(1, int(len(pairs) * validation_fraction))
    return pairs[:-validation_size], pairs[-validation_size:]


def _pad(sequences: list[list[int]], device: torch.device) -> torch.Tensor:
    max_length = max(len(sequence) for sequence in sequences)
    output = torch.full(
        (len(sequences), max_length),
        PAD_TOKEN_ID,
        dtype=torch.long,
        device=device,
    )
    for row, sequence in enumerate(sequences):
        output[row, : len(sequence)] = torch.tensor(sequence, device=device)
    return output


def make_translation_batch(
    pairs: list[tuple[str, str]],
    source_tokenizer: WordTokenizer,
    target_tokenizer: WordTokenizer,
    batch_size: int,
    max_source_length: int,
    max_target_length: int,
    device: torch.device,
) -> TranslationBatch:
    indices = torch.randint(0, len(pairs), (batch_size,)).tolist()
    selected = [pairs[index] for index in indices]
    source_ids = _pad(
        [source_tokenizer.encode(source, max_source_length) for source, _ in selected],
        device,
    )
    complete_targets = _pad(
        [
            target_tokenizer.encode(target, max_target_length + 1)
            for _, target in selected
        ],
        device,
    )
    target_input_ids = complete_targets[:, :-1]
    labels = complete_targets[:, 1:]
    return TranslationBatch(
        source_ids=source_ids,
        target_input_ids=target_input_ids,
        labels=labels,
        source_padding_mask=source_ids != PAD_TOKEN_ID,
        target_padding_mask=target_input_ids != PAD_TOKEN_ID,
    )
