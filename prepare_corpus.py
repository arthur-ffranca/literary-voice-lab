#!/usr/bin/env python3
"""Baixa, valida, limpa e amostra uma obra definida no manifesto."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import unicodedata
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "corpus_manifest.csv"
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
METADATA_DIR = ROOT / "data" / "metadata"

START_PATTERN = re.compile(
    r"^\*{3}\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*$",
    re.IGNORECASE | re.MULTILINE,
)
END_PATTERN = re.compile(
    r"^\*{3}\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*$",
    re.IGNORECASE | re.MULTILINE,
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_entry(book_slug: str) -> dict[str, str]:
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        entries = list(csv.DictReader(handle))
    for entry in entries:
        if entry["book_slug"] == book_slug:
            return entry
    choices = ", ".join(entry["book_slug"] for entry in entries)
    raise SystemExit(f"Livro desconhecido: {book_slug}. Opções: {choices}")


def download(url: str) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "literary-stylometry-research/0.1"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        if response.status != 200:
            raise RuntimeError(f"Download retornou HTTP {response.status}")
        return response.read()


def validate_header(text: str, entry: dict[str, str]) -> dict[str, bool]:
    header = text[:10_000].casefold()
    title_tokens = [
        token.casefold()
        for token in re.findall(r"[A-Za-z]+", entry["title"])
        if len(token) > 3
    ]
    title_ok = sum(token in header for token in title_tokens) >= max(
        1, len(title_tokens) // 2
    )
    language_ok = f"language: {entry['language']}".casefold() in header
    author_ok = entry["author"].split()[-1].casefold() in header
    return {
        "title": title_ok,
        "language": language_ok,
        "author": author_ok,
    }


def strip_gutenberg(text: str) -> tuple[str, int, int]:
    start = START_PATTERN.search(text)
    if not start:
        raise RuntimeError("Marcador START do Project Gutenberg não encontrado")
    body_start = text.find("\n", start.end())
    body_start = start.end() if body_start == -1 else body_start + 1
    end = END_PATTERN.search(text, body_start)
    if not end:
        raise RuntimeError("Marcador END do Project Gutenberg não encontrado")
    return text[body_start : end.start()], body_start, end.start()


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.splitlines())
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def distributed_sample(text: str, limit: int) -> tuple[str, dict[str, object]]:
    if len(text) <= limit:
        return text, {
            "strategy": "full_text",
            "source_ranges": [[0, len(text)]],
        }

    separators = "\n\n"
    chunk_count = 20
    usable = limit - len(separators) * (chunk_count - 1)
    chunk_size = usable // chunk_count
    maximum_start = len(text) - chunk_size
    starts = [
        round(index * maximum_start / (chunk_count - 1))
        for index in range(chunk_count)
    ]
    chunks: list[str] = []
    ranges: list[list[int]] = []

    for index, initial_start in enumerate(starts):
        start = initial_start
        end = min(len(text), start + chunk_size)
        if index > 0:
            next_break = text.find("\n", start)
            if next_break != -1 and next_break < end:
                start = next_break + 1
        if index < chunk_count - 1:
            previous_break = text.rfind("\n", start, end)
            if previous_break > start:
                end = previous_break
        chunks.append(text[start:end].strip())
        ranges.append([start, end])

    sampled = separators.join(chunks).strip() + "\n"
    return sampled, {
        "strategy": "twenty_distributed_chunks",
        "chunk_count": chunk_count,
        "source_ranges": ranges,
    }


def text_statistics(text: str) -> dict[str, int]:
    normalized_lines = text.replace("\r\n", "\n").replace("\r", "\n")
    words = re.findall(r"\b[\w’'-]+\b", text, flags=re.UNICODE)
    sentences = re.findall(r"[.!?]+(?:[\"'”’]+)?(?=\s|$)", text)
    return {
        "characters": len(text),
        "words": len(words),
        "sentences_estimated": len(sentences),
        "paragraphs": len(
            [p for p in normalized_lines.split("\n\n") if p.strip()]
        ),
        "unique_characters": len(set(text)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--book", required=True, help="book_slug do manifesto")
    parser.add_argument("--force", action="store_true", help="refaz o download")
    args = parser.parse_args()

    entry = load_entry(args.book)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    raw_path = RAW_DIR / f"{args.book}.txt"
    processed_path = PROCESSED_DIR / f"{args.book}.txt"
    metadata_path = METADATA_DIR / f"{args.book}.json"

    if raw_path.exists() and not args.force:
        raw_bytes = raw_path.read_bytes()
        source = "cache"
    else:
        raw_bytes = download(entry["text_url"])
        raw_path.write_bytes(raw_bytes)
        source = "download"

    raw_text = raw_bytes.decode("utf-8-sig")
    checks = validate_header(raw_text, entry)
    if not all(checks.values()):
        raise RuntimeError(f"Falha na validação do cabeçalho: {checks}")

    body, body_start, body_end = strip_gutenberg(raw_text)
    clean_text = normalize_text(body)
    sampled_text, sampling = distributed_sample(
        clean_text,
        int(entry["max_characters"]),
    )
    processed_path.write_text(sampled_text, encoding="utf-8", newline="\n")

    processed_bytes = sampled_text.encode("utf-8")
    metadata = {
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "manifest_entry": entry,
        "validation": checks,
        "gutenberg_body_range": [body_start, body_end],
        "sampling": sampling,
        "raw": {
            "path": raw_path.relative_to(ROOT).as_posix(),
            "bytes": len(raw_bytes),
            "sha256": sha256(raw_bytes),
            "statistics": text_statistics(raw_text),
        },
        "clean_full": {
            "statistics": text_statistics(clean_text),
        },
        "processed": {
            "path": processed_path.relative_to(ROOT).as_posix(),
            "bytes": len(processed_bytes),
            "sha256": sha256(processed_bytes),
            "statistics": text_statistics(sampled_text),
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
