# Resultados dos modelos autorais

Quatro LSTMs foram treinadas com a mesma arquitetura, vocabulário global, sequência de 50 caracteres, batch 128, três épocas e splits equivalentes.

## Métricas finais

| Autor | Tempo | Train accuracy | Val. accuracy | Val. loss | Test accuracy | Test loss |
|---|---:|---:|---:|---:|---:|---:|
| Fyodor Dostoyevsky | 576 s | 51,57% | **53,95%** | **1,5344** | 52,71% | 1,5666 |
| Leo Tolstoy | 588 s | **52,51%** | 52,99% | 1,5825 | **53,52%** | **1,5480** |
| Joseph Conrad | 611 s | 50,83% | 53,06% | 1,5881 | 51,79% | 1,6229 |
| Anton Chekhov | 609 s | 50,77% | 51,75% | 1,5917 | 51,57% | 1,6021 |

As diferenças são pequenas e não devem ser interpretadas como uma classificação de qualidade literária. Elas medem a previsibilidade de caracteres nos splits definidos.

![Comparação dos modelos autorais](screenshots/author-model-comparison.png)

## Evolução por época

| Autor | Época 1 val. acc. | Época 2 | Época 3 |
|---|---:|---:|---:|
| Dostoyevsky | 46,81% | 51,78% | **53,95%** |
| Tolstoy | 45,62% | 50,45% | **52,99%** |
| Conrad | 45,67% | 50,77% | **53,06%** |
| Chekhov | 44,57% | 49,50% | **51,75%** |

## Geração com seeds pré-registradas

### Dostoyevsky

> He looked at the door and thought with all at her light in his offition, and for only the earth. But I’ve some have a grive to the added the face...

### Tolstoy

> She entered the room and saw with all at her hand for his malstan, but which his son had been bedree to the soldiers, and the affections...

### Conrad

> The darkness beyond the river with a roath before a little of the bot of his master... as the corn in the sphere... with all the love made for the fear...

### Chekhov

> It was a quiet evening when which the word gof, and the books; and an the money... home who doctor... the room...

Os textos mostram diferenças lexicais preliminares, mas três épocas ainda produzem palavras inventadas e sintaxe instável. A análise estilística e emocional exigirá métricas próprias; não pode ser inferida apenas desses exemplos.

## Artefatos

- JSON completo por autor: `author_results/`.
- Métricas finais: `author_model_summary.csv`.
- Métricas por época: `author_epoch_metrics.csv`.
- Modelos e logs grandes: `artifacts/`, excluído do Git.
