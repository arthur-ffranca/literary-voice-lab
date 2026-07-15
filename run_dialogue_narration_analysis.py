#!/usr/bin/env python3
"""Compare authorship attribution on dialogue-heavy and narration-heavy passages."""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


ROOT = Path(__file__).resolve().parent
DATASET_MANIFEST = ROOT / "dataset_manifest.csv"
CORPUS_MANIFEST = ROOT / "corpus_manifest.csv"
OUTPUT_DIR = ROOT / "authorship_results"
AUTHORS = ["dostoyevsky", "tolstoy", "conrad", "chekhov"]
BLOCKS_PER_AUTHOR_PER_GROUP = 20

# The corpus contains both Unicode smart quotes and their mojibake form.
MOJIBAKE_OPEN = "".join(chr(code) for code in (0x00E2, 0x20AC, 0x0153))
MOJIBAKE_CLOSE = "".join(chr(code) for code in (0x00E2, 0x20AC, 0x009D))
QUOTE_PAIRS = [(chr(34), chr(34)), (chr(0x201C), chr(0x201D)), (MOJIBAKE_OPEN, MOJIBAKE_CLOSE)]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def dialogue_ratio(text: str) -> float:
    """Approximate share of characters inside quoted speech."""

    spoken = 0
    for opening, closing in QUOTE_PAIRS:
        pattern = re.escape(opening) + r"(.*?)" + re.escape(closing)
        spoken += sum(len(match.group(1)) for match in re.finditer(pattern, text, re.DOTALL))
    return min(spoken / max(len(text), 1), 1.0)


def book_folds() -> list[dict[str, str]]:
    books = read_csv(CORPUS_MANIFEST)
    by_author = {
        author: [row["book_slug"] for row in books if row["author_slug"] == author]
        for author in AUTHORS
    }
    return [
        {author: by_author[author][index] for author in AUTHORS}
        for index in range(3)
    ]


def select_balanced_extremes(rows: list[dict[str, object]]) -> dict[str, list[dict[str, object]]]:
    groups: dict[str, list[dict[str, object]]] = {"narration": [], "dialogue": []}
    by_author: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_author[str(row["author_slug"])].append(row)
    for author in AUTHORS:
        ranked = sorted(by_author[author], key=lambda row: float(row["dialogue_ratio"]))
        groups["narration"].extend(ranked[:BLOCKS_PER_AUTHOR_PER_GROUP])
        groups["dialogue"].extend(ranked[-BLOCKS_PER_AUTHOR_PER_GROUP:])
    return groups


def evaluate(group_rows: list[dict[str, object]], group: str) -> dict[str, object]:
    all_true: list[str] = []
    all_predicted: list[str] = []
    folds_summary: list[dict[str, object]] = []
    for fold_number, held_out in enumerate(book_folds(), start=1):
        train = [row for row in group_rows if row["book_slug"] != held_out[row["author_slug"]]]
        test = [row for row in group_rows if row["book_slug"] == held_out[row["author_slug"]]]
        vectorizer = TfidfVectorizer(
            analyzer="char", ngram_range=(3, 5), min_df=2, max_features=100_000,
            sublinear_tf=True, lowercase=False, dtype=np.float32,
        )
        train_matrix = vectorizer.fit_transform([str(row["text"]) for row in train])
        test_matrix = vectorizer.transform([str(row["text"]) for row in test])
        classifier = LogisticRegression(C=4.0, max_iter=2_000, class_weight="balanced", random_state=42)
        classifier.fit(train_matrix, [str(row["author_slug"]) for row in train])
        predicted = classifier.predict(test_matrix).tolist()
        true = [str(row["author_slug"]) for row in test]
        all_true.extend(true)
        all_predicted.extend(predicted)
        folds_summary.append(
            {
                "fold": fold_number,
                "train_samples": len(train),
                "test_samples": len(test),
                "accuracy": round(float(accuracy_score(true, predicted)), 6),
            }
        )
    ratios = [float(row["dialogue_ratio"]) for row in group_rows]
    composition: dict[str, dict[str, int]] = {}
    for author in AUTHORS:
        books = defaultdict(int)
        for row in group_rows:
            if row["author_slug"] == author:
                books[str(row["book_slug"])] += 1
        composition[author] = dict(sorted(books.items()))
    return {
        "group": group,
        "samples": len(group_rows),
        "mean_dialogue_ratio": round(float(np.mean(ratios)), 6),
        "accuracy": round(float(accuracy_score(all_true, all_predicted)), 6),
        "macro_f1": round(float(f1_score(all_true, all_predicted, average="macro")), 6),
        "book_composition": composition,
        "folds": folds_summary,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for row in read_csv(DATASET_MANIFEST):
        text = (ROOT / row["path"]).read_text(encoding="utf-8")
        rows.append({**row, "text": text, "dialogue_ratio": dialogue_ratio(text)})
    groups = select_balanced_extremes(rows)
    results = [evaluate(groups[name], name) for name in ("narration", "dialogue")]
    output = {
        "method": "leave-one-book-out character TF-IDF + logistic regression",
        "selection": "20 lowest and 20 highest dialogue-ratio blocks per author",
        "results": results,
    }
    output_path = OUTPUT_DIR / "dialogue_vs_narration_metrics.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    figure, axis = plt.subplots(figsize=(7, 4.5))
    labels = [str(result["group"]).title() for result in results]
    values = [float(result["accuracy"]) * 100 for result in results]
    bars = axis.bar(labels, values, color=["#5b7db1", "#c77c48"])
    axis.set_ylim(0, 100)
    axis.set_ylabel("Accuracy (%)")
    axis.set_title("Authorship accuracy: narration vs dialogue")
    for bar, value in zip(bars, values, strict=True):
        axis.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.2f}%", ha="center")
    figure.tight_layout()
    chart_path = OUTPUT_DIR / "dialogue_vs_narration_accuracy.png"
    figure.savefig(chart_path, dpi=180)
    plt.close(figure)

    for result in results:
        print(
            f"{result['group']}: accuracy={float(result['accuracy']):.2%}, "
            f"dialogue={float(result['mean_dialogue_ratio']):.1%}, samples={result['samples']}"
        )
    print(f"Results: {output_path.relative_to(ROOT)}")
    print(f"Chart: {chart_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
