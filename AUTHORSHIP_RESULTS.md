# Atribuição de autoria

## Baseline com blocos dos mesmos livros

Método: TF-IDF de n-gramas de caracteres de tamanho 3–5, limitado a 100 mil features, seguido de regressão logística.

| Split | Accuracy | Macro F1 | Acaso |
|---|---:|---:|---:|
| Validação | 100,00% | 100,00% | 25,00% |
| Teste | 100,00% | 100,00% | 25,00% |

Esse resultado não é suficiente como evidência de estilo autoral porque blocos dos mesmos livros aparecem nos três splits. Nomes, personagens, lugares e temas podem facilitar a classificação.

## Leave-one-book-out

Em cada rodada, o classificador aprende com duas obras de cada autor e é avaliado na terceira obra, completamente ausente do treinamento.

| Rodada | Accuracy | Macro F1 |
|---:|---:|---:|
| 1 | 88,75% | 88,35% |
| 2 | 96,25% | 96,24% |
| 3 | 90,00% | 90,20% |
| **Agregado** | **91,67%** | **91,64%** |

![Matriz de confusão leave-one-book-out](authorship_results/leave_one_book_out_confusion_matrix.png)

## Matriz agregada

| Autor real | Dostoyevsky | Tolstoy | Conrad | Chekhov | Acertos |
|---|---:|---:|---:|---:|---:|
| Dostoyevsky | **53** | 5 | 2 | 0 | 88,33% |
| Tolstoy | 10 | **49** | 1 | 0 | 81,67% |
| Conrad | 0 | 1 | **59** | 0 | 98,33% |
| Chekhov | 0 | 1 | 0 | **59** | 98,33% |

## Interpretação preliminar

O resultado agregado está muito acima do acaso e indica que existem sinais persistentes entre obras do mesmo autor. A principal confusão ocorreu entre Dostoyevsky e Tolstoy. Isso pode refletir proximidade estilística, contexto literário russo, tradução ou efeito do tradutor. Constance Garnett aparece em todas as obras de Dostoyevsky e em `Anna Karenina`, além de duas coletâneas de Chekhov.

O teste ainda não isola completamente estilo autoral. Próximos controles possíveis:

1. Remover nomes próprios e entidades antes da classificação.
2. Usar apenas palavras funcionais e pontuação.
3. Medir o efeito do tradutor.
4. Comparar n-gramas com features estilométricas interpretáveis.
5. Repetir com segmentos menores e maiores.

## Ablação de nomes próprios e lugares

Uma aproximação baseada em capitalização mascarou nomes próprios, sobrenomes, cidades, países e outros tokens capitalizados dentro das frases. O leave-one-book-out foi repetido sem alterar os demais parâmetros.

| Condição | Accuracy | Macro F1 | Variação |
|---|---:|---:|---:|
| Texto original | 91,67% | 91,64% | — |
| Nomes próprios/lugares mascarados | 89,58% | 89,59% | −2,09 p.p. |

![Matriz sem nomes próprios](authorship_results/leave_one_book_out_masked_names_confusion_matrix.png)

A pequena queda indica que personagens e lugares ajudam, mas não são responsáveis pela maior parte do sinal de autoria. Tchékhov permaneceu em 59/60. Conrad caiu de 59 para 57; Dostoyevsky de 53 para 52; Tolstoy de 49 para 47. A confusão principal continuou entre Dostoyevsky e Tolstoy.

A máscara é uma aproximação baseada em capitalização e não substitui um sistema completo de reconhecimento de entidades. Essa limitação deve acompanhar a interpretação.

## Artefatos

- `authorship_results/baseline_metrics.json`
- `authorship_results/leave_one_book_out_metrics.json`
- `authorship_results/test_predictions.csv`
- `authorship_results/validation_predictions.csv`
- `authorship_results/test_confusion_matrix.png`
- `authorship_results/leave_one_book_out_confusion_matrix.png`
- `authorship_results/leave_one_book_out_masked_names_metrics.json`
- `authorship_results/leave_one_book_out_masked_names_confusion_matrix.png`
