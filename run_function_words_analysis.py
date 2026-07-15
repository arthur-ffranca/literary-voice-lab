#!/usr/bin/env python3
"""Authorship attribution using only English function words."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


ROOT = Path(__file__).resolve().parent
DATASET_MANIFEST = ROOT / "dataset_manifest.csv"
CORPUS_MANIFEST = ROOT / "corpus_manifest.csv"
OUTPUT_DIR = ROOT / "authorship_results"
AUTHORS = ["dostoyevsky", "tolstoy", "conrad", "chekhov"]
WORD = re.compile(r"[A-Za-z]+")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def only_function_words(text: str) -> str:
    """Keep a standard English stop-word inventory as a proxy for function words."""

    return " ".join(word.lower() for word in WORD.findall(text) if word.lower() in ENGLISH_STOP_WORDS)


def book_folds() -> list[dict[str, str]]:
    books = read_csv(CORPUS_MANIFEST)
    by_author = {
        author: [row["book_slug"] for row in books if row["author_slug"] == author]
        for author in AUTHORS
    }
    return [{author: by_author[author][index] for author in AUTHORS} for index in range(3)]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_csv(DATASET_MANIFEST)
    for row in rows:
        row["text"] = only_function_words((ROOT / row["path"]).read_text(encoding="utf-8"))

    all_true: list[str] = []
    all_predicted: list[str] = []
    fold_results: list[dict[str, object]] = []
    for fold_number, held_out in enumerate(book_folds(), start=1):
        train = [row for row in rows if row["book_slug"] != held_out[row["author_slug"]]]
        test = [row for row in rows if row["book_slug"] == held_out[row["author_slug"]]]
        vectorizer = TfidfVectorizer(
            analyzer="word", ngram_range=(1, 3), min_df=2, sublinear_tf=True, dtype=np.float32,
        )
        train_matrix = vectorizer.fit_transform([row["text"] for row in train])
        test_matrix = vectorizer.transform([row["text"] for row in test])
        classifier = LogisticRegression(C=4.0, max_iter=2_000, class_weight="balanced", random_state=42)
        classifier.fit(train_matrix, [row["author_slug"] for row in train])
        predicted = classifier.predict(test_matrix).tolist()
        true = [row["author_slug"] for row in test]
        all_true.extend(true)
        all_predicted.extend(predicted)
        fold_results.append(
            {
                "fold": fold_number,
                "features": int(train_matrix.shape[1]),
                "accuracy": round(float(accuracy_score(true, predicted)), 6),
            }
        )
        print(f"Fold {fold_number}: accuracy={accuracy_score(true, predicted):.2%}")

    accuracy = accuracy_score(all_true, all_predicted)
    macro_f1 = f1_score(all_true, all_predicted, average="macro")
    matrix = confusion_matrix(all_true, all_predicted, labels=AUTHORS).tolist()
    result = {
        "method": "leave-one-book-out TF-IDF + logistic regression",
        "input": "standard English stop-word inventory only; word 1-3 grams",
        "chance_accuracy": 0.25,
        "samples": len(all_true),
        "accuracy": round(float(accuracy), 6),
        "macro_f1": round(float(macro_f1), 6),
        "confusion_matrix": matrix,
        "folds": fold_results,
    }
    output_path = OUTPUT_DIR / "function_words_metrics.json"
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    baseline = json.loads((OUTPUT_DIR / "leave_one_book_out_metrics.json").read_text(encoding="utf-8"))
    values = [float(baseline["aggregate"]["accuracy"]) * 100, accuracy * 100]
    figure, axis = plt.subplots(figsize=(7, 4.5))
    bars = axis.bar(["Full text", "Function words"], values, color=["#5b7db1", "#789b65"])
    axis.set_ylim(0, 100)
    axis.set_ylabel("Accuracy (%)")
    axis.set_title("Authorship attribution from function words")
    for bar, value in zip(bars, values, strict=True):
        axis.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.2f}%", ha="center")
    figure.tight_layout()
    chart_path = OUTPUT_DIR / "function_words_accuracy.png"
    figure.savefig(chart_path, dpi=180)
    plt.close(figure)

    print(f"Aggregate: accuracy={accuracy:.2%}, macro_f1={macro_f1:.2%}")
    print(f"Results: {output_path.relative_to(ROOT)}")
    print(f"Chart: {chart_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
