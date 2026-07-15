#!/usr/bin/env python3
"""Audita o tamanho limpo de todas as obras antes de definir o corpus comum."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from prepare_corpus import (
    MANIFEST,
    RAW_DIR,
    ROOT,
    download,
    normalize_text,
    sha256,
    strip_gutenberg,
    text_statistics,
    validate_header,
)


CSV_OUTPUT = ROOT / "corpus_size_audit.csv"
JSON_OUTPUT = ROOT / "corpus_size_audit.json"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        entries = list(csv.DictReader(handle))

    results: list[dict[str, object]] = []

    for index, entry in enumerate(entries, start=1):
        slug = entry["book_slug"]
        raw_path = RAW_DIR / f"{slug}.txt"
        if raw_path.exists():
            raw_bytes = raw_path.read_bytes()
            source = "cache"
        else:
            raw_bytes = download(entry["text_url"])
            raw_path.write_bytes(raw_bytes)
            source = "download"

        raw_text = raw_bytes.decode("utf-8-sig")
        checks = validate_header(raw_text, entry)
        if not all(checks.values()):
            raise RuntimeError(f"Falha de identidade em {slug}: {checks}")

        body, _, _ = strip_gutenberg(raw_text)
        clean_text = normalize_text(body)
        stats = text_statistics(clean_text)
        clean_hash = sha256(clean_text.encode("utf-8"))

        result = {
            "author": entry["author"],
            "book_slug": slug,
            "title": entry["title"],
            "gutenberg_id": entry["gutenberg_id"],
            "translator": entry["translator"],
            "source": source,
            "characters": stats["characters"],
            "words": stats["words"],
            "sentences_estimated": stats["sentences_estimated"],
            "paragraphs": stats["paragraphs"],
            "sha256_clean_full": clean_hash,
        }
        results.append(result)
        print(
            f"[{index:02d}/{len(entries):02d}] {entry['author']} — "
            f"{entry['title']}: {stats['characters']:,} caracteres ({source})"
        )

    fieldnames = list(results[0].keys())
    with CSV_OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    JSON_OUTPUT.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    smallest = min(results, key=lambda item: int(item["characters"]))
    print("\nMENOR OBRA LIMPA")
    print(f"{smallest['title']} — {int(smallest['characters']):,} caracteres")
    print(f"CSV: {CSV_OUTPUT.relative_to(ROOT)}")
    print(f"JSON: {JSON_OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
