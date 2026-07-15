#!/usr/bin/env python3
"""Transforma erros de atribuiÃ§Ã£o em um relatÃ³rio legÃ­vel para inspeÃ§Ã£o."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "authorship_results"

parser = argparse.ArgumentParser()
parser.add_argument("--variant", default="")
args = parser.parse_args()
INPUT = RESULTS / f"leave_one_book_out{args.variant}_predictions.json"
OUTPUT = RESULTS / f"confused_passages{args.variant}.md"


def title(value: str) -> str:
    return value.replace("_", " ").title()


def main() -> None:
    predictions = json.loads(INPUT.read_text(encoding="utf-8"))
    mistakes = [row for row in predictions if not row["correct"]]
    pairs = Counter(
        (row["true_author"], row["predicted_author"]) for row in mistakes
    )

    lines = [
        "# Trechos confundidos pelo classificador",
        "",
        "Avaliacao leave-one-book-out: o modelo foi treinado em duas obras de cada "
        "autor e testado na terceira. Cada item abaixo Ã© um bloco textual que o "
        "modelo atribuiu ao autor errado.",
        "",
        f"Foram **{len(mistakes)} erros em {len(predictions)} blocos**.",
        "",
        "## Onde se concentram os erros",
        "",
    ]
    for (true_author, predicted_author), count in pairs.most_common():
        lines.append(
            f"- {title(true_author)} -> {title(predicted_author)}: **{count}** bloco(s)"
        )

    for index, row in enumerate(mistakes, start=1):
        signals = row["signals_for_predicted_over_true"]
        signal_text = ", ".join(
            f"`{item['ngram']}` ({item['contribution']:+.3f})" for item in signals
        )
        lines.extend(
            [
                "",
                f"## {index}. {title(row['book_slug'])}, bloco {row['chunk']}",
                "",
                f"- **Verdadeiro:** {title(row['true_author'])}",
                f"- **Previsto:** {title(row['predicted_author'])}",
                f"- **Posicao na obra:** caracteres {row['source_start']}-{row['source_end']}",
                f"- **Sinais que favoreceram a previsao:** {signal_text}",
                "",
                "> " + row["excerpt"].replace("\n", " "),
            ]
        )

    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"RelatÃ³rio: {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
