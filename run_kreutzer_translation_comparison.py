#!/usr/bin/env python3
"""Compare emotional vocabulary in English and Editora 34 Kreutzer translations."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parent
DATASET_MANIFEST = ROOT / "dataset_manifest.csv"
OUTPUT_DIR = ROOT / "authorship_results"
DEFAULT_PORTUGUESE_PDF = Path(
    r"C:\Users\otavi\Downloads\A Sonata a Kreutzer (Ed. 34 - T - Lev Tolstoi).pdf"
)
WORD_EN = re.compile(r"[A-Za-z]+")
WORD_PT = re.compile(r"[^\W\d_]+", flags=re.UNICODE)

parser = argparse.ArgumentParser()
parser.add_argument("--portuguese-pdf", type=Path, default=DEFAULT_PORTUGUESE_PDF)
args = parser.parse_args()


# Category-aligned but language-specific, transparent exploratory vocabularies.
LEXICON_EN = {
    "guilt_remorse": {"guilt", "guilty", "conscience", "sin", "sins", "sinful", "remorse", "remorseful", "repent", "repented", "repentance", "forgive", "forgiveness", "blame", "blamed", "fault"},
    "shame_humiliation": {"shame", "ashamed", "humiliation", "humiliated", "humble", "insult", "insulted", "contempt", "contemptible", "scorn", "scornful", "degraded"},
    "despair_misery": {"despair", "desperate", "hopeless", "misery", "miserable", "wretched", "sorrow", "sorrowful", "grief", "melancholy", "lonely", "solitude", "gloom", "dreary", "suffering", "suffered", "suffer"},
    "fear_anxiety": {"fear", "afraid", "fright", "frightened", "terror", "terrified", "dread", "dreadful", "anxiety", "anxious", "panic", "panicstricken"},
    "jealousy_possessiveness": {"jealous", "jealousy", "suspect", "suspected", "suspicion", "possess", "possessed", "possession", "betray", "betrayed", "infidelity", "adultery"},
    "anger_hatred": {"anger", "angry", "rage", "raged", "furious", "fury", "hate", "hated", "hatred", "wrath", "resentment", "resentful", "spite", "spiteful"},
    "desire_passion": {"desire", "desired", "passion", "passionate", "lust", "love", "loved", "longing", "longed", "temptation", "tempted"},
    "violence": {"murder", "murdered", "murderer", "kill", "killed", "killing", "death", "dead", "blood", "blooded", "knife", "weapon", "strike", "struck", "violence", "violent", "assault"},
}
LEXICON_PT = {
    "guilt_remorse": {"culpa", "culpado", "culpada", "consciência", "pecado", "pecados", "remorso", "arrependimento", "arrepender", "perdão", "perdoar"},
    "shame_humiliation": {"vergonha", "envergonhado", "envergonhada", "humilhação", "humilhado", "humilhada", "desprezo", "insulto", "insultado"},
    "despair_misery": {"desespero", "desesperado", "desesperada", "miséria", "miserável", "melancolia", "solidão", "sofrimento", "sofrer", "infeliz"},
    "fear_anxiety": {"medo", "receio", "pavor", "terror", "horror", "ansiedade", "ansioso", "assustado"},
    "jealousy_possessiveness": {"ciúme", "ciumento", "ciumenta", "enciumado", "enciumada", "suspeita", "suspeitar", "posse", "possessivo", "traição", "adultério"},
    "anger_hatred": {"raiva", "ódio", "odio", "furioso", "furiosa", "fúria", "furia", "ressentimento", "rancor"},
    "desire_passion": {"desejo", "desejava", "desejar", "paixão", "paixoes", "luxúria", "amor", "amava", "anseio", "tentação"},
    "violence": {"assassinato", "assassino", "matar", "matou", "morte", "morto", "sangue", "faca", "arma", "violência", "violento", "golpe"},
}


def english_text() -> str:
    with DATASET_MANIFEST.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["book_slug"] == "kreutzer_sonata"]
    # Gutenberg #689 is a collection. The next story starts in chunk 12;
    # begin after the final title occurrence in the front matter.
    collection = "\n".join(
        (ROOT / row["path"]).read_text(encoding="utf-8")
        for row in sorted(rows, key=lambda row: int(row["chunk"]))
        if int(row["chunk"]) < 12
    )
    titles = list(re.finditer(r"THE KREUTZER SONATA\.", collection, re.IGNORECASE))
    if len(titles) < 2:
        raise ValueError("Could not isolate The Kreutzer Sonata in Gutenberg #689")
    return collection[titles[1].end():]


def score(text: str, word_pattern: re.Pattern[str], lexicon: dict[str, set[str]]) -> dict[str, object]:
    counts = Counter(word_pattern.findall(text.lower()))
    words = sum(counts.values())
    categories = {}
    for category, terms in lexicon.items():
        term_counts = {term: counts[term] for term in terms if counts[term]}
        hits = sum(term_counts.values())
        categories[category] = {
            "hits": hits,
            "per_10k_words": round(hits * 10_000 / words, 2),
            "top_terms": dict(sorted(term_counts.items(), key=lambda item: (-item[1], item[0]))[:8]),
        }
    return {"words": words, "categories": categories}


def main() -> None:
    if not args.portuguese_pdf.is_file():
        raise FileNotFoundError(f"Portuguese PDF not found: {args.portuguese_pdf}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    portuguese = "\n".join(page.extract_text() or "" for page in PdfReader(args.portuguese_pdf).pages)
    english = english_text()
    scores = {
        "english_gutenberg_benjamin_r_tucker": score(english, WORD_EN, LEXICON_EN),
        "portuguese_editora_34": score(portuguese, WORD_PT, LEXICON_PT),
    }
    output = {
        "work": "The Kreutzer Sonata",
        "method": "category-aligned exploratory emotion codebooks; occurrences per 10,000 words",
        "caveat": "Lexicons are language-specific and approximate. The comparison measures emphasis in translated vocabulary, not translation quality or character psychology.",
        "scores": scores,
    }
    json_path = OUTPUT_DIR / "kreutzer_translation_comparison.json"
    json_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    categories = list(LEXICON_EN)
    labels = [category.replace("_", "\n") for category in categories]
    english_values = [scores["english_gutenberg_benjamin_r_tucker"]["categories"][category]["per_10k_words"] for category in categories]
    portuguese_values = [scores["portuguese_editora_34"]["categories"][category]["per_10k_words"] for category in categories]
    positions = list(range(len(categories)))
    figure, axis = plt.subplots(figsize=(15, 6.5))
    width = 0.36
    axis.bar([position - width / 2 for position in positions], english_values, width, label="English - Benjamin R. Tucker", color="#5b7db1")
    axis.bar([position + width / 2 for position in positions], portuguese_values, width, label="Portuguese - Editora 34", color="#b35c45")
    axis.set_xticks(positions, labels)
    axis.set_ylabel("Occurrences per 10,000 words")
    axis.set_title("The Kreutzer Sonata: emotional vocabulary across translations")
    axis.legend()
    figure.tight_layout()
    chart_path = OUTPUT_DIR / "kreutzer_translation_comparison.png"
    figure.savefig(chart_path, dpi=180)
    plt.close(figure)

    for category in categories:
        print(
            f"{category}: English={english_values[categories.index(category)]:.2f}; "
            f"Editora34={portuguese_values[categories.index(category)]:.2f}"
        )
    print(f"Results: {json_path.relative_to(ROOT)}")
    print(f"Chart: {chart_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
