# Corpus literário

O próximo experimento compara quatro autores usando três obras por autor, todas em inglês e obtidas do Project Gutenberg.

| Autor | Obras | Limite planejado |
|---|---|---:|
| Fyodor Dostoyevsky | Crime and Punishment; Notes from the Underground; The Brothers Karamazov | até 900 mil caracteres |
| Leo Tolstoy | Anna Karenina; The Kreutzer Sonata; War and Peace | até 900 mil caracteres |
| Joseph Conrad | Heart of Darkness; Lord Jim; The Secret Agent | até 900 mil caracteres |
| Anton Chekhov | The Lady with the Dog; The Duel; The Black Monk | até 900 mil caracteres |

## Regra de preparação

1. Baixar o texto puro indicado em `corpus_manifest.csv`.
2. Confirmar título, autor, idioma e marcador inicial.
3. Remover cabeçalho e licença do Project Gutenberg.
4. Normalizar quebras de linha sem remover pontuação literária.
5. Limitar cada obra a no máximo 200 mil caracteres.
6. Selecionar trechos distribuídos ao longo da obra, não apenas o início.
7. Preservar cada livro separadamente e registrar seu tamanho final.

O manifesto é a fonte de verdade para IDs, traduções e URLs. Os textos baixados não devem ser commitados; somente scripts, manifesto, hashes e estatísticas entram no repositório.

## Primeira validação

`Notes from the Underground` foi preparado integralmente pelo `prepare_corpus.py`:

- identidade, autor e idioma: aprovados;
- marcadores START e END: encontrados;
- 239.706 caracteres limpos;
- 44.201 palavras;
- 525 parágrafos;
- texto completo utilizado;
- segunda execução feita por cache;
- hash processado idêntico nas duas execuções.

![Validação de Notes from the Underground](screenshots/corpus-notes-validation.png)

## Auditoria de tamanho das obras

| Autor | Obra | Caracteres limpos |
|---|---|---:|
| Fyodor Dostoyevsky | Crime and Punishment | 1.134.998 |
| Fyodor Dostoyevsky | Notes from the Underground | 239.706 |
| Fyodor Dostoyevsky | The Brothers Karamazov | 1.934.702 |
| Leo Tolstoy | Anna Karenina | 1.964.470 |
| Leo Tolstoy | The Kreutzer Sonata and Other Stories | 352.581 |
| Leo Tolstoy | War and Peace | 3.206.590 |
| Joseph Conrad | Heart of Darkness | **209.879** |
| Joseph Conrad | Lord Jim | 709.763 |
| Joseph Conrad | The Secret Agent | 521.770 |
| Anton Chekhov | The Lady with the Dog and Other Stories | 395.331 |
| Anton Chekhov | The Duel and Other Stories | 407.438 |
| Anton Chekhov | The Black Monk and Other Stories | 383.490 |

A menor obra é `Heart of Darkness`. O limite comum adotado é **200 mil caracteres por obra**, produzindo **600 mil caracteres por autor**. Obras maiores são representadas por 20 blocos distribuídos ao longo do texto.

Os resultados completos e hashes estão em `corpus_size_audit.csv` e `corpus_size_audit.json`.

## Corpus equilibrado processado

As doze obras foram processadas com limite de 200 mil caracteres e 20 blocos distribuídos por obra.

| Autor | Obras | Caracteres finais | Palavras | Parágrafos |
|---|---:|---:|---:|---:|
| Anton Chekhov | 3 | 596.243 | 105.842 | 2.271 |
| Joseph Conrad | 3 | 595.989 | 107.125 | 1.097 |
| Fyodor Dostoyevsky | 3 | 596.155 | 108.547 | 1.642 |
| Leo Tolstoy | 3 | 596.438 | 105.807 | 2.668 |

A diferença entre o maior e o menor corpus autoral é de apenas **449 caracteres**, aproximadamente **0,075%**. A quantidade de palavras também ficou próxima. A variação de parágrafos foi preservada por ser uma possível característica estrutural do corpus, não um erro de balanceamento.

Os dados tabulares estão em `processed_corpus_summary.csv`; hashes e intervalos de cada obra estão em `data/metadata/`.

## Datasets autorais segmentados

Cada obra foi materializada em 20 blocos independentes. Os blocos 5 e 15 são usados para validação; 10 e 20 para teste; os demais para treino. Nenhuma sequência deverá atravessar livros ou blocos.

| Autor | Treino | Validação | Teste |
|---|---:|---:|---:|
| Anton Chekhov | 48 blocos / 476.700 chars | 6 / 59.701 | 6 / 59.785 |
| Joseph Conrad | 48 blocos / 476.666 chars | 6 / 59.642 | 6 / 59.624 |
| Fyodor Dostoyevsky | 48 blocos / 476.863 chars | 6 / 59.599 | 6 / 59.636 |
| Leo Tolstoy | 48 blocos / 477.055 chars | 6 / 59.641 | 6 / 59.685 |

Total: 240 blocos, sendo 192 de treino, 24 de validação e 24 de teste. O vocabulário global compartilhado possui 106 caracteres.

O `dataset_manifest.csv` registra autor, obra, bloco, split, intervalo original, tamanho, hash e caminho. O `global_vocabulary.json` fixa o mesmo mapeamento de caracteres para todos os modelos.
