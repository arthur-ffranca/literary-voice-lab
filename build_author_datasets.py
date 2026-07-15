#!/usr/bin/env python3
"""Materializa segmentos independentes e o manifesto dos datasets autorais."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

from prepare_corpus import (
    MANIFEST,
    METADATA_DIR,
    RAW_DIR,
    ROOT,
    normalize_text,
    strip_gutenberg,
)


SEGMENTS_DIR = ROOT / "data" / "segments"
DATASET_MANIFEST = ROOT / "dataset_manifest.csv"
VOCABULARY_OUTPUT = ROOT / "global_vocabulary.json"

VALIDATION_CHUNKS = {5, 15}
TEST_CHUNKS = {10, 20}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def count_words(text: str) -> int:
    return len(re.findall(r"\b[\w’'-]+\b", text, flags=re.UNICODE))


def split_for_chunk(chunk_number: int) -> str:
    if chunk_number in VALIDATION_CHUNKS:
        return "validation"
    if chunk_number in TEST_CHUNKS:
        return "test"
    return "train"


def main() -> None:
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        books = list(csv.DictReader(handle))

    rows: list[dict[str, object]] = []
    vocabulary: set[str] = set()

    for book in books:
        slug = book["book_slug"]
        metadata_path = METADATA_DIR / f"{slug}.json"
        raw_path = RAW_DIR / f"{slug}.txt"
        if not metadata_path.exists() or not raw_path.exists():
            raise RuntimeError(
                f"Prepare a obra antes de construir segmentos: {slug}"
            )

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        ranges = metadata["sampling"]["source_ranges"]
        if len(ranges) != 20:
            raise RuntimeError(
                f"{slug} possui {len(ranges)} blocos; eram esperados 20"
            )

        raw_text = raw_path.read_bytes().decode("utf-8-sig")
        body, _, _ = strip_gutenberg(raw_text)
        clean_text = normalize_text(body)

        book_dir = (
            SEGMENTS_DIR / book["author_slug"] / book["book_slug"]
        )
        book_dir.mkdir(parents=True, exist_ok=True)

        for index, source_range in enumerate(ranges, start=1):
            start, end = map(int, source_range)
            segment = clean_text[start:end].strip() + "\n"
            segment_path = book_dir / f"chunk_{index:02d}.txt"
            segment_path.write_text(
                segment,
                encoding="utf-8",
                newline="\n",
            )
            vocabulary.update(segment)

            rows.append(
                {
                    "author": book["author"],
                    "author_slug": book["author_slug"],
                    "title": book["title"],
                    "book_slug": book["book_slug"],
                    "gutenberg_id": book["gutenberg_id"],
                    "chunk": index,
                    "split": split_for_chunk(index),
                    "source_start": start,
                    "source_end": end,
                    "characters": len(segment),
                    "words": count_words(segment),
                    "sha256": sha256_text(segment),
                    "path": segment_path.relative_to(ROOT).as_posix(),
                }
            )

    fieldnames = list(rows[0].keys())
    with DATASET_MANIFEST.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    sorted_vocabulary = sorted(vocabulary)
    vocabulary_payload = {
        "size": len(sorted_vocabulary),
        "characters": sorted_vocabulary,
        "character_to_index": {
            character: index
            for index, character in enumerate(sorted_vocabulary)
        },
        "sha256": sha256_text("".join(sorted_vocabulary)),
    }
    VOCABULARY_OUTPUT.write_text(
        json.dumps(vocabulary_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    print(f"Segmentos: {len(rows)}")
    print(f"Autores: {len(set(row['author_slug'] for row in rows))}")
    print(f"Obras: {len(set(row['book_slug'] for row in rows))}")
    for split in ("train", "validation", "test"):
        count = sum(row["split"] == split for row in rows)
        characters = sum(
            int(row["characters"])
            for row in rows
            if row["split"] == split
        )
        print(f"{split}: {count} blocos, {characters:,} caracteres")
    print(f"Vocabulário global: {len(sorted_vocabulary)} caracteres")
    print(f"Manifesto: {DATASET_MANIFEST.relative_to(ROOT)}")
    print(f"Vocabulário: {VOCABULARY_OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
