"""Download and prepare a larger English-French parallel corpus."""

from __future__ import annotations

import argparse
import random
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from examples.translation.data import tokenize_words


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_URL = "https://www.manythings.org/anki/fra-eng.zip"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "translation" / "fra-eng.tsv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare English-French sentence pairs from Tatoeba/ManyThings."
    )
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-pairs", type=int, default=50_000)
    parser.add_argument("--max-source-tokens", type=int, default=20)
    parser.add_argument("--max-target-tokens", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def download_archive(url: str, destination: Path) -> None:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "PyTorch-Transformer dataset preparation"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        destination.write_bytes(response.read())


def read_pairs(
    archive_path: Path,
    max_source_tokens: int,
    max_target_tokens: int,
) -> list[tuple[str, str]]:
    with zipfile.ZipFile(archive_path) as archive:
        candidates = [name for name in archive.namelist() if name.endswith("fra.txt")]
        if len(candidates) != 1:
            raise ValueError("Expected exactly one fra.txt file in the archive")
        lines = archive.read(candidates[0]).decode("utf-8").splitlines()

    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for line in lines:
        columns = line.split("\t")
        if len(columns) < 2:
            continue
        source = " ".join(columns[0].strip().split())
        target = " ".join(columns[1].strip().split())
        pair = (source, target)
        if not source or not target or pair in seen:
            continue
        if len(tokenize_words(source)) > max_source_tokens:
            continue
        if len(tokenize_words(target)) > max_target_tokens:
            continue
        seen.add(pair)
        pairs.append(pair)
    return pairs


def write_dataset(output: Path, pairs: list[tuple[str, str]], source_url: str) -> None:
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        "".join(f"{source}\t{target}\n" for source, target in pairs),
        encoding="utf-8",
    )
    temporary.replace(output)

    attribution = output.with_suffix(".ATTRIBUTION.txt")
    attribution.write_text(
        "English-French sentence pairs from the Tatoeba Project via ManyThings.\n"
        f"Source: {source_url}\n"
        "Tatoeba: https://tatoeba.org/\n"
        "License: Creative Commons Attribution 2.0 France (CC BY 2.0 FR).\n"
        "License URL: https://creativecommons.org/licenses/by/2.0/fr/\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.max_pairs <= 1:
        raise ValueError("--max-pairs must be greater than one")
    if args.max_source_tokens <= 0 or args.max_target_tokens <= 0:
        raise ValueError("token limits must be positive")
    if args.output.exists() and not args.force:
        raise FileExistsError(f"{args.output} already exists; pass --force to replace it")

    with tempfile.TemporaryDirectory(prefix="fra-eng-") as temporary_directory:
        archive_path = Path(temporary_directory) / "fra-eng.zip"
        print(f"Downloading {args.url}")
        download_archive(args.url, archive_path)
        pairs = read_pairs(
            archive_path,
            args.max_source_tokens,
            args.max_target_tokens,
        )

    random.Random(args.seed).shuffle(pairs)
    selected = pairs[: args.max_pairs]
    if len(selected) < 2:
        raise ValueError("Filtering left fewer than two sentence pairs")
    write_dataset(args.output, selected, args.url)
    print(f"Prepared {len(selected):,} of {len(pairs):,} filtered pairs")
    print(f"Dataset: {args.output.expanduser().resolve()}")
    print(f"Attribution: {args.output.with_suffix('.ATTRIBUTION.txt').resolve()}")


if __name__ == "__main__":
    main()
