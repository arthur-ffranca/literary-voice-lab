#!/usr/bin/env python3
"""Atribuição de autoria deixando uma obra inteira por autor fora do treino."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


ROOT = Path(__file__).resolve().parent
DATASET_MANIFEST = ROOT / "dataset_manifest.csv"
CORPUS_MANIFEST = ROOT / "corpus_manifest.csv"
OUTPUT_DIR = ROOT / "authorship_results"
AUTHORS = ["dostoyevsky", "tolstoy", "conrad", "chekhov"]


parser = argparse.ArgumentParser()
parser.add_argument("--mask-proper-names", action="store_true")
parser.add_argument("--mask-russian-names", action="store_true")
parser.add_argument("--drop-contents-blocks", action="store_true")
parser.add_argument("--strip-punctuation", action="store_true")
parser.add_argument("--mask-russian-context", action="store_true")
args = parser.parse_args()


CAPITALIZED_TOKEN = re.compile(r"\b[A-Z][a-z]+(?:[-’'][A-Z]?[a-z]+)*\b")


def mask_proper_names(text: str) -> str:
    """Mascara tokens capitalizados fora do início aparente de sentença."""

    def replace(match: re.Match[str]) -> str:
        prefix = text[: match.start()].rstrip(' \t\n\r"“‘')
        if not prefix or prefix[-1] in ".!?":
            return match.group(0)
        return "<NAME>"

    return CAPITALIZED_TOKEN.sub(replace, text)


RUSSIAN_NAME_MARKER = re.compile(
    r"\b[A-Z][a-z]+(?:ovitch|evitch|ovich|evich|ovna|evna|ov|ova|sky|ski)\b"
)
RUSSIAN_CONTEXT_MARKER = re.compile(
    r"\b(?:"
    r"tea|vodka|samovar|kvass|r(?:ou)?bles?|kopecks?|versts?|arshins?|"
    r"peasants?|peasantry|fields?|villages?|estates?|palaces?|rooms?|lodgings?|"
    r"apartments?|houses?|monaster(?:y|ies)|church(?:es)?|courts?|tribunals?|"
    r"offices?|streets?|avenues?|squares?|carriages?|sledges?|servants?|"
    r"governess(?:es)?|princes?|princesses|counts?|countesses|generals?|"
    r"colonels?|lieutenants?|merchants?|landowners?|landlad(?:y|ies)|"
    r"petersburg|moscow|kiev|tashkend|russia|russian"
    r")\b",
    re.IGNORECASE,
)


def mask_russian_names(text: str) -> str:
    """Mask Russian surname and patronymic markers, including at sentence start."""

    return RUSSIAN_NAME_MARKER.sub("<RUSSIAN_NAME>", text)


def mask_russian_context(text: str) -> str:
    """Mask shared Russian social, geographic, and material context vocabulary."""

    return RUSSIAN_CONTEXT_MARKER.sub("<RUSSIAN_CONTEXT>", text)


def strip_punctuation(text: str) -> str:
    """Remove punctuation and typographic encoding artifacts for a control run."""

    return re.sub(r"\s+", " ", re.sub(r"[^A-Za-z0-9\s]", " ", text)).strip()


def is_contents_block(row: dict[str, str]) -> bool:
    """Detect an editorial contents block rather than narrative prose."""

    opening = (ROOT / row["path"]).read_text(encoding="utf-8")[:1_500]
    return "\nContents\n" in opening or "\nTABLE OF CONTENTS\n" in opening


def load_rows() -> list[dict[str, str]]:
    with DATASET_MANIFEST.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def book_folds() -> list[dict[str, str]]:
    with CORPUS_MANIFEST.open(encoding="utf-8", newline="") as handle:
        books = list(csv.DictReader(handle))
    by_author = {
        author: [row["book_slug"] for row in books if row["author_slug"] == author]
        for author in AUTHORS
    }
    return [
        {author: by_author[author][fold_index] for author in AUTHORS}
        for fold_index in range(3)
    ]


def texts_and_labels(
    rows: list[dict[str, str]],
) -> tuple[list[str], list[str]]:
    texts = [(ROOT / row["path"]).read_text(encoding="utf-8") for row in rows]
    if args.mask_proper_names:
        texts = [mask_proper_names(text) for text in texts]
    if args.mask_russian_names:
        texts = [mask_russian_names(text) for text in texts]
    if args.mask_russian_context:
        texts = [mask_russian_context(text) for text in texts]
    if args.strip_punctuation:
        texts = [strip_punctuation(text) for text in texts]
    labels = [row["author_slug"] for row in rows]
    return texts, labels


def excerpt(text: str, limit: int = 700) -> str:
    """Deixa um trecho de bloco legÃ­vel para inspeÃ§Ã£o no relatÃ³rio."""

    compact = " ".join(text.split())
    return compact[:limit] + ("â€¦" if len(compact) > limit else "")


def top_signals(
    matrix: object,
    row_index: int,
    classifier: LogisticRegression,
    vectorizer: TfidfVectorizer,
    true_author: str,
    predicted_author: str,
    limit: int = 8,
) -> list[dict[str, object]]:
    """N-gramas que mais favoreceram a previsÃ£o sobre o autor verdadeiro."""

    classes = classifier.classes_.tolist()
    true_index = classes.index(true_author)
    predicted_index = classes.index(predicted_author)
    # A diferenÃ§a de pesos mostra quais traÃ§os fizeram predicted vencer true.
    contributions = matrix[row_index].multiply(
        classifier.coef_[predicted_index] - classifier.coef_[true_index]
    ).tocoo()
    names = vectorizer.get_feature_names_out()
    ranked = sorted(
        zip(contributions.data, contributions.col, strict=True),
        reverse=True,
    )[:limit]
    return [
        {"ngram": str(names[column]), "contribution": round(float(value), 5)}
        for value, column in ranked
    ]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix_parts = []
    if args.mask_proper_names:
        suffix_parts.append("masked_names")
    if args.mask_russian_names:
        suffix_parts.append("masked_russian")
    if args.drop_contents_blocks:
        suffix_parts.append("no_contents")
    if args.mask_russian_context:
        suffix_parts.append("masked_russian_context")
    if args.strip_punctuation:
        suffix_parts.append("no_punctuation")
    suffix = "_" + "_".join(suffix_parts) if suffix_parts else ""
    all_rows = load_rows()
    if args.drop_contents_blocks:
        before = len(all_rows)
        all_rows = [row for row in all_rows if not is_contents_block(row)]
        print(f"Contents blocks removed: {before - len(all_rows)}")
    folds = book_folds()
    fold_results: list[dict[str, object]] = []
    all_true: list[str] = []
    all_predicted: list[str] = []
    prediction_rows: list[dict[str, object]] = []

    for fold_number, held_out in enumerate(folds, start=1):
        train_rows = [
            row
            for row in all_rows
            if row["book_slug"] != held_out[row["author_slug"]]
        ]
        test_rows = [
            row
            for row in all_rows
            if row["book_slug"] == held_out[row["author_slug"]]
        ]
        train_texts, train_labels = texts_and_labels(train_rows)
        test_texts, test_labels = texts_and_labels(test_rows)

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
        test_matrix = vectorizer.transform(test_texts)
        classifier = LogisticRegression(
            C=4.0,
            max_iter=2_000,
            class_weight="balanced",
            random_state=42,
        )
        classifier.fit(train_matrix, train_labels)
        predictions = classifier.predict(test_matrix)

        for row_index, (row, text, true_author, predicted_author) in enumerate(
            zip(test_rows, test_texts, test_labels, predictions, strict=True)
        ):
            wrong = true_author != predicted_author
            prediction_rows.append(
                {
                    "fold": fold_number,
                    "book_slug": row["book_slug"],
                    "chunk": row["chunk"],
                    "source_start": row["source_start"],
                    "source_end": row["source_end"],
                    "path": row["path"],
                    "true_author": true_author,
                    "predicted_author": str(predicted_author),
                    "correct": not wrong,
                    "excerpt": excerpt(text),
                    "signals_for_predicted_over_true": (
                        top_signals(
                            test_matrix,
                            row_index,
                            classifier,
                            vectorizer,
                            true_author,
                            str(predicted_author),
                        )
                        if wrong
                        else []
                    ),
                }
            )

        accuracy = accuracy_score(test_labels, predictions)
        macro_f1 = f1_score(test_labels, predictions, average="macro")
        matrix = confusion_matrix(test_labels, predictions, labels=AUTHORS)
        fold_results.append(
            {
                "fold": fold_number,
                "held_out_books": held_out,
                "train_samples": len(train_labels),
                "test_samples": len(test_labels),
                "features": int(train_matrix.shape[1]),
                "accuracy": round(float(accuracy), 6),
                "macro_f1": round(float(macro_f1), 6),
                "confusion_matrix": matrix.tolist(),
            }
        )
        all_true.extend(test_labels)
        all_predicted.extend(predictions.tolist())
        print(
            f"Fold {fold_number}: accuracy={accuracy:.2%}, "
            f"macro_f1={macro_f1:.2%}"
        )

    aggregate_matrix = confusion_matrix(all_true, all_predicted, labels=AUTHORS)
    aggregate_accuracy = accuracy_score(all_true, all_predicted)
    aggregate_f1 = f1_score(all_true, all_predicted, average="macro")

    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(aggregate_matrix, cmap="viridis")
    del image
    axis.set_xticks(range(len(AUTHORS)), AUTHORS, rotation=30, ha="right")
    axis.set_yticks(range(len(AUTHORS)), AUTHORS)
    axis.set_xlabel("Predicted author")
    axis.set_ylabel("True author")
    axis.set_title("Leave-one-book-out authorship attribution")
    for row_index in range(len(AUTHORS)):
        for column_index in range(len(AUTHORS)):
            axis.text(
                column_index,
                row_index,
                str(aggregate_matrix[row_index, column_index]),
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
            )
    figure.tight_layout()
    figure.savefig(
        OUTPUT_DIR / f"leave_one_book_out{suffix}_confusion_matrix.png",
        dpi=180,
    )
    plt.close(figure)

    result = {
        "method": "leave-one-book-out character TF-IDF + logistic regression",
        "chance_accuracy": 0.25,
        "folds": fold_results,
        "aggregate": {
            "samples": len(all_true),
            "accuracy": round(float(aggregate_accuracy), 6),
            "macro_f1": round(float(aggregate_f1), 6),
            "confusion_matrix": aggregate_matrix.tolist(),
        },
    }
    output_path = OUTPUT_DIR / f"leave_one_book_out{suffix}_metrics.json"
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    predictions_path = OUTPUT_DIR / f"leave_one_book_out{suffix}_predictions.json"
    predictions_path.write_text(
        json.dumps(prediction_rows, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"Agregado: accuracy={aggregate_accuracy:.2%}, "
        f"macro_f1={aggregate_f1:.2%}"
    )
    print(f"Resultado: {output_path.relative_to(ROOT)}")
    print(f"PrevisÃµes: {predictions_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
