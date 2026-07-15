#!/usr/bin/env python3
"""Baseline de atribuição de autoria com n-gramas de caracteres."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "dataset_manifest.csv"
OUTPUT_DIR = ROOT / "authorship_results"
AUTHORS = ["dostoyevsky", "tolstoy", "conrad", "chekhov"]


def load_split(split: str) -> tuple[list[str], list[str], list[dict[str, str]]]:
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == split]
    texts = [(ROOT / row["path"]).read_text(encoding="utf-8") for row in rows]
    labels = [row["author_slug"] for row in rows]
    return texts, labels, rows


def evaluate(
    name: str,
    labels: list[str],
    predictions: np.ndarray,
    rows: list[dict[str, str]],
) -> dict[str, object]:
    accuracy = accuracy_score(labels, predictions)
    macro_f1 = f1_score(labels, predictions, average="macro")
    matrix = confusion_matrix(labels, predictions, labels=AUTHORS)
    report = classification_report(
        labels,
        predictions,
        labels=AUTHORS,
        output_dict=True,
        zero_division=0,
    )

    prediction_path = OUTPUT_DIR / f"{name}_predictions.csv"
    with prediction_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "author_true",
            "author_predicted",
            "book_slug",
            "chunk",
            "path",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row, predicted in zip(rows, predictions, strict=True):
            writer.writerow(
                {
                    "author_true": row["author_slug"],
                    "author_predicted": predicted,
                    "book_slug": row["book_slug"],
                    "chunk": row["chunk"],
                    "path": row["path"],
                }
            )

    display = ConfusionMatrixDisplay(matrix, display_labels=AUTHORS)
    figure, axis = plt.subplots(figsize=(8, 7))
    display.plot(ax=axis, cmap="viridis", colorbar=False, values_format="d")
    axis.set_title(f"Authorship attribution — {name}")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / f"{name}_confusion_matrix.png", dpi=180)
    plt.close(figure)

    return {
        "samples": len(labels),
        "accuracy": round(float(accuracy), 6),
        "macro_f1": round(float(macro_f1), 6),
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "predictions_csv": prediction_path.relative_to(ROOT).as_posix(),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_texts, train_labels, _ = load_split("train")
    validation_texts, validation_labels, validation_rows = load_split("validation")
    test_texts, test_labels, test_rows = load_split("test")

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        min_df=2,
        max_features=100_000,
        sublinear_tf=True,
        lowercase=False,
        dtype=np.float32,
    )
    train_matrix = vectorizer.fit_transform(train_texts)
    validation_matrix = vectorizer.transform(validation_texts)
    test_matrix = vectorizer.transform(test_texts)

    classifier = LogisticRegression(
        C=4.0,
        max_iter=2_000,
        class_weight="balanced",
        random_state=42,
    )
    classifier.fit(train_matrix, train_labels)

    validation_predictions = classifier.predict(validation_matrix)
    test_predictions = classifier.predict(test_matrix)

    feature_names = vectorizer.get_feature_names_out()
    top_features: dict[str, list[dict[str, object]]] = {}
    for class_index, author in enumerate(classifier.classes_):
        indices = np.argsort(classifier.coef_[class_index])[-20:][::-1]
        top_features[author] = [
            {
                "feature": feature_names[index],
                "weight": round(float(classifier.coef_[class_index, index]), 6),
            }
            for index in indices
        ]

    result = {
        "method": "character TF-IDF (3-5 grams) + logistic regression",
        "chance_accuracy": 0.25,
        "authors": AUTHORS,
        "train_samples": len(train_labels),
        "features": int(train_matrix.shape[1]),
        "validation": evaluate(
            "validation",
            validation_labels,
            validation_predictions,
            validation_rows,
        ),
        "test": evaluate("test", test_labels, test_predictions, test_rows),
        "top_features": top_features,
        "limitation": (
            "Blocks from the same books occur across train/validation/test; "
            "content and character names may contribute to attribution."
        ),
    }
    result_path = OUTPUT_DIR / "baseline_metrics.json"
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    print(f"Amostras de treino: {len(train_labels)}")
    print(f"Features TF-IDF: {train_matrix.shape[1]:,}")
    print(
        "Validação — accuracy: "
        f"{result['validation']['accuracy']:.2%}, "
        f"macro F1: {result['validation']['macro_f1']:.2%}"
    )
    print(
        "Teste — accuracy: "
        f"{result['test']['accuracy']:.2%}, "
        f"macro F1: {result['test']['macro_f1']:.2%}"
    )
    print(f"Resultado: {result_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
