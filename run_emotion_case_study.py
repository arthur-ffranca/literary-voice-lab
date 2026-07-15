#!/usr/bin/env python3
"""Exploratory emotion map for three high-tension Russian novels."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
DATASET_MANIFEST = ROOT / "dataset_manifest.csv"
OUTPUT_DIR = ROOT / "authorship_results"
WORD = re.compile(r"[A-Za-z]+")

WORKS = {
    "notes_from_underground": "Notes from Underground",
    "crime_and_punishment": "Crime and Punishment",
    "kreutzer_sonata": "The Kreutzer Sonata",
}

# Transparent exploratory codebook. These terms operationalize literary themes;
# they do not diagnose characters or establish the meaning of every occurrence.
EMOTION_LEXICON = {
    "guilt_remorse": {
        "guilt", "guilty", "conscience", "sin", "sins", "sinful", "remorse",
        "remorseful", "repent", "repented", "repentance", "forgive", "forgiveness",
        "blame", "blamed", "fault",
    },
    "shame_humiliation": {
        "shame", "ashamed", "humiliation", "humiliated", "humble", "insult",
        "insulted", "contempt", "contemptible", "scorn", "scornful", "degraded",
    },
    "despair_misery": {
        "despair", "desperate", "hopeless", "misery", "miserable", "wretched",
        "sorrow", "sorrowful", "grief", "melancholy", "lonely", "solitude",
        "gloom", "dreary", "suffering", "suffered", "suffer",
    },
    "fear_anxiety": {
        "fear", "afraid", "fright", "frightened", "terror", "terrified", "dread",
        "dreadful", "anxiety", "anxious", "panic", "panicstricken",
    },
    "jealousy_possessiveness": {
        "jealous", "jealousy", "suspect", "suspected", "suspicion", "possess",
        "possessed", "possession", "betray", "betrayed", "infidelity", "adultery",
    },
    "anger_hatred": {
        "anger", "angry", "rage", "raged", "furious", "fury", "hate", "hated",
        "hatred", "wrath", "resentment", "resentful", "spite", "spiteful",
    },
    "desire_passion": {
        "desire", "desired", "passion", "passionate", "lust", "love", "loved",
        "longing", "longed", "temptation", "tempted",
    },
    "violence": {
        "murder", "murdered", "murderer", "kill", "killed", "killing", "death",
        "dead", "blood", "blooded", "knife", "weapon", "strike", "struck",
        "violence", "violent", "assault",
    },
}


def load_books() -> dict[str, str]:
    with DATASET_MANIFEST.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    books: dict[str, list[tuple[int, str]]] = {slug: [] for slug in WORKS}
    for row in rows:
        slug = row["book_slug"]
        if slug in books:
            books[slug].append((int(row["chunk"]), (ROOT / row["path"]).read_text(encoding="utf-8")))
    return {slug: "\n".join(text for _, text in sorted(chunks)) for slug, chunks in books.items()}


def analyze(text: str) -> dict[str, object]:
    tokens = WORD.findall(text.lower())
    counts = Counter(tokens)
    total = len(tokens)
    categories = {}
    for category, terms in EMOTION_LEXICON.items():
        term_counts = {term: counts[term] for term in terms if counts[term]}
        hits = sum(term_counts.values())
        categories[category] = {
            "hits": hits,
            "per_10k_words": round(hits * 10_000 / total, 2),
            "top_terms": dict(sorted(term_counts.items(), key=lambda item: (-item[1], item[0]))[:6]),
        }
    return {"words": total, "categories": categories}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    books = load_books()
    results = {slug: analyze(text) for slug, text in books.items()}
    output = {
        "method": "transparent exploratory emotion codebook, normalized per 10,000 words",
        "caveat": "Lexical counts identify emotional vocabulary, not character psychology or narrative meaning.",
        "works": {slug: {"title": WORKS[slug], **results[slug]} for slug in WORKS},
    }
    json_path = OUTPUT_DIR / "emotion_case_study_metrics.json"
    json_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    categories = list(EMOTION_LEXICON)
    labels = [category.replace("_", "\n") for category in categories]
    positions = np.arange(len(categories))
    width = 0.25
    figure, axis = plt.subplots(figsize=(15, 6.5))
    colors = ["#6b5b95", "#b35c45", "#4d7c66"]
    for index, slug in enumerate(WORKS):
        values = [results[slug]["categories"][category]["per_10k_words"] for category in categories]
        axis.bar(positions + (index - 1) * width, values, width, label=WORKS[slug], color=colors[index])
    axis.set_xticks(positions, labels)
    axis.set_ylabel("Occurrences per 10,000 words")
    axis.set_title("Exploratory emotional vocabulary by novel")
    axis.legend()
    figure.tight_layout()
    chart_path = OUTPUT_DIR / "emotion_case_study.png"
    figure.savefig(chart_path, dpi=180)
    plt.close(figure)

    lines = ["# Emotional vocabulary case study", "", output["caveat"], ""]
    for slug, title in WORKS.items():
        lines.extend([f"## {title}", f"Words analyzed: {results[slug]['words']:,}", ""])
        for category in categories:
            data = results[slug]["categories"][category]
            terms = ", ".join(f"{term} ({count})" for term, count in data["top_terms"].items()) or "none"
            lines.append(f"- **{category}:** {data['per_10k_words']:.2f}/10k; {terms}")
        lines.append("")
    report_path = OUTPUT_DIR / "emotion_case_study.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    for slug in WORKS:
        strongest = sorted(
            results[slug]["categories"].items(),
            key=lambda item: item[1]["per_10k_words"], reverse=True,
        )[:3]
        summary = ", ".join(f"{name}={data['per_10k_words']:.2f}" for name, data in strongest)
        print(f"{WORKS[slug]}: {summary}")
    print(f"Results: {json_path.relative_to(ROOT)}")
    print(f"Chart: {chart_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
