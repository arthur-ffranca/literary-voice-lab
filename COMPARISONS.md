# Comparison framework and results

This document organizes each experiment as a comparable research card. Accuracy
experiments use the same strict protocol where stated: leave one complete book
out for each author, train on the other two books, and evaluate on the held-out
books. Interpretive studies are labeled separately and must not be read as
classification benchmarks.

## Summary

| ID | Comparison | Question | Main result | What it shows |
|---|---|---|---:|---|
| C01 | Full text baseline | Can authors be identified across unseen books? | 91.67% accuracy | Strong signal remains beyond same-book leakage. |
| C02 | Proper names masked | Do names and places drive the result? | 89.58% | They help, but do not explain the result. |
| C03 | Russian markers + contents removed | What remains without Russian surnames and editorial contents? | 89.36% | Shared Russian markers are useful cues, but not the main signal. |
| C04 | Russian-world vocabulary masked | Do setting and social-context words decide authorship? | 91.25% | Material and geographic context has minimal discriminative effect. |
| C05 | Punctuation removed | How much does graphic rhythm matter? | 78.75% | Dialogue, punctuation, and edition-level rhythm matter strongly. |
| C06 | Function words only | Does syntactic cadence carry author signal? | 75.00% | A large author signal remains after content words are removed. |
| C07 | Dialogue vs narration | Is authorship clearer in dialogue-heavy passages? | 75.00% vs 58.75% | Dialogue-rich passages were easier, with an important book-composition caveat. |
| C08 | Emotional case study | Which emotional vocabularies dominate three high-tension novels? | descriptive | Vocabulary aligns with distinct emotional profiles. |
| C09 | Kreutzer translations | Does emotional emphasis shift across translations? | descriptive | English and Editora 34 preserve the core but redistribute emphasis. |

## Standard card

Every future comparison should include:

1. **Question and hypothesis** - what literary or technical claim is being tested.
2. **Data and control** - works, translations, preprocessing, split, and what was removed or retained.
3. **Metric** - accuracy and macro F1 for classifiers; normalized lexical rate for interpretive studies.
4. **Result** - one primary number plus a chart or matrix.
5. **Interpretation** - what the result supports, in plain literary language.
6. **Limit** - what the result cannot establish or what remains confounded.
7. **Artifact** - script, JSON, chart, and report paths.

## C01 - Full-text baseline

**Question.** Can a character-level model identify authors when every test book was absent from training?

**Control.** Four authors, three books per author, 20 distributed blocks per book. In each of three folds, one whole book per author is held out. Character TF-IDF (3-5 grams) plus logistic regression.

**Result.** Accuracy **91.67%**; macro F1 **91.64%**; 240 test blocks.

**Interpretation.** The model recognizes substantial cross-book signal, not merely passages from a previously seen book.

**Limit.** Author, translator, edition, period, and language are not fully separable in this corpus.

**Artifacts.** `run_leave_one_book_out.py`; `authorship_results/leave_one_book_out_metrics.json`.

## C02 - Proper names masked

**Question.** Are capitalized names and places the main shortcut?

**Control.** Same protocol as C01. Capitalized tokens outside apparent sentence openings are replaced with `<NAME>`.

**Result.** Accuracy **89.58%**; macro F1 **89.59%**.

**Interpretation.** Proper names contribute, but most performance remains without them.

**Limit.** The heuristic can mask ordinary capitalized words and miss some sentence-initial names.

**Artifacts.** `run_leave_one_book_out.py --mask-proper-names`; `authorship_results/leave_one_book_out_masked_names_metrics.json`.

## C03 - Russian surname markers and contents blocks

**Question.** What happens after reducing Russian patronymics/surnames and removing editorial tables of contents?

**Control.** Same protocol, with 5 contents blocks removed and surname/patronymic markers such as `-vitch` masked.

**Result.** Accuracy **89.36%**; macro F1 **89.00%**.

**Interpretation.** The model loses useful distributional cues, but remains far above chance.

**Limit.** This is a combined intervention: it cannot isolate the effect of names from the effect of removing contents blocks.

**Artifacts.** `run_leave_one_book_out.py --mask-russian-names --drop-contents-blocks`; `authorship_results/leave_one_book_out_masked_russian_no_contents_metrics.json`.

## C04 - Shared Russian-world vocabulary

**Question.** Do the shared social and geographic details of Russian fiction explain the classification?

**Control.** Terms for currency, tea, vodka, peasants, houses, palaces, titles, transport, cities, and institutions are replaced with `<RUSSIAN_CONTEXT>`.

**Result.** Accuracy **91.25%**; macro F1 **91.20%**.

**Interpretation.** This shared setting is literary meaningful but barely discriminates author in this model.

**Limit.** The vocabulary list is curated and necessarily incomplete.

**Artifacts.** `run_leave_one_book_out.py --mask-russian-context`; `authorship_results/leave_one_book_out_masked_russian_context_metrics.json`.

## C05 - Punctuation and typographic rhythm

**Question.** How much authorship signal depends on punctuation and edition-level graphic rhythm?

**Control.** Same protocol as C01, with all punctuation removed.

**Result.** Accuracy **78.75%**; macro F1 **78.20%**.

**Interpretation.** Punctuation, dialogue framing, pauses, and typographic rhythm carry a large fraction of the available signal.

**Limit.** Removing all punctuation is intentionally extreme; it also changes token boundaries and readability.

**Artifacts.** `run_leave_one_book_out.py --strip-punctuation`; `authorship_results/leave_one_book_out_no_punctuation_metrics.json`.

## C06 - Function words only

**Question.** Does an author signal survive when content vocabulary is removed?

**Control.** Same leave-one-book-out protocol. Only a standard English function-word inventory is retained; word 1-3 grams are modeled.

**Result.** Accuracy **75.00%**; macro F1 **74.70%**.

**Interpretation.** Articles, pronouns, auxiliaries, and connectives retain a strong signal consistent with syntactic cadence.

**Limit.** The English stop-word inventory is a proxy for function words and reflects translation as well as authorial style.

**Artifacts.** `run_function_words_analysis.py`; `authorship_results/function_words_metrics.json`; `authorship_results/function_words_accuracy.png`.

## C07 - Dialogue versus narration

**Question.** Is attribution easier in dialogue-heavy passages?

**Control.** For each author, the 20 lowest and 20 highest dialogue-ratio blocks are selected. The same leave-one-book-out approach is then applied within each subset.

**Result.** Narration: **58.75%** accuracy, mean dialogue share 8.3%. Dialogue: **75.00%** accuracy, mean dialogue share 60.4%.

**Interpretation.** The classifier performs better where dialogue and interaction are prominent.

**Limit.** Passage mode and book composition are entangled: for example, *Notes from Underground* dominates the Dostoevsky narration subset and *The Kreutzer Sonata* is strongly represented in Tolstoy dialogue.

**Artifacts.** `run_dialogue_narration_analysis.py`; `authorship_results/dialogue_vs_narration_metrics.json`; `authorship_results/dialogue_vs_narration_accuracy.png`.

## C08 - Emotional case study

**Question.** Do three high-tension works display distinct emotional vocabularies?

**Control.** *Notes from Underground*, *Crime and Punishment*, and *The Kreutzer Sonata* are measured with a transparent exploratory English codebook. Rates are normalized per 10,000 words.

**Result.** *Notes*: desire/passion, anger/hatred, shame/humiliation. *Crime*: fear/anxiety and violence. *Kreutzer*: desire/passion, violence, guilt/remorse, and fear/anxiety.

**Interpretation.** The vocabulary supports different emotional centers without claiming to diagnose characters or exhaust literary meaning.

**Limit.** This is a curated lexical analysis, not contextual sentiment analysis.

**Artifacts.** `run_emotion_case_study.py`; `authorship_results/emotion_case_study_metrics.json`; `authorship_results/emotion_case_study.png`.

## C09 - The Kreutzer Sonata across translations

**Question.** Does emotional emphasis change between the public-domain English translation and the supplied Editora 34 Portuguese edition?

**Control.** Category-aligned, language-specific transparent codebooks; rates normalized per 10,000 words. The English text is the Gutenberg translation by Benjamin R. Tucker; the Portuguese text is the user-supplied Editora 34 PDF.

**Result.** English has relatively higher lexical rates for guilt/remorse, fear/anxiety, jealousy/possessiveness, and violence. Editora 34 has relatively higher desire/passion and anger/hatred. The Portuguese text contains 23 explicit jealousy forms: 19 `ciúme`, 2 `ciumento`, and 2 `enciumado`.

**Interpretation.** Both translations preserve the emotional core, while the Editora 34 vocabulary makes the desire - jealousy - anger/hatred escalation more explicit.

**Limit.** Different language-specific lexicons are approximate; results measure lexical emphasis, not translation quality. The Editora 34 PDF is not copied into the repository.

**Artifacts.** `run_kreutzer_translation_comparison.py`; `authorship_results/kreutzer_translation_comparison.json`; `authorship_results/kreutzer_translation_comparison.png`.
