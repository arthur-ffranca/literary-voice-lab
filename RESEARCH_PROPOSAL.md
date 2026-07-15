# Proposta de pesquisa

## Título provisório

**Estilo literário em pequena escala: aprendizagem estilométrica e emocional de autores clássicos por redes neurais recorrentes em hardware doméstico**

## Resumo

Este projeto investiga até que ponto modelos recorrentes de pequeno porte conseguem capturar, distinguir e reproduzir características estilísticas e emocionais presentes em traduções inglesas de autores clássicos. O estudo utiliza um corpus equilibrado de doze obras atribuídas a Fyodor Dostoyevsky, Leo Tolstoy, Joseph Conrad e Anton Chekhov. Cada autor será representado por três obras, com seleção controlada de até 200 mil caracteres por obra.

Os modelos serão treinados sob as mesmas condições em uma NVIDIA GeForce GTX 1660 Ti Max-Q com 6 GB de VRAM, executando TensorFlow no Ubuntu via WSL2. A investigação combina geração textual com LSTM, estilometria tradicional, classificação de autoria, análise de sentimentos e emoções, visualização de embeddings e avaliação qualitativa orientada por leitura literária.

O objetivo não é afirmar que uma rede neural compreende literatura ou emoções, mas medir quais sinais linguísticos ela aprende, quais diferenças entre autores permanecem detectáveis e em que medida os textos gerados reproduzem padrões observáveis do corpus.

## Pergunta principal

> Até que ponto redes neurais recorrentes pequenas, treinadas em corpus literários equilibrados, conseguem capturar e reproduzir diferenças estilísticas e emocionais entre autores clássicos?

## Perguntas secundárias

1. A quantidade de texto melhora continuamente a qualidade da geração ou apresenta retornos decrescentes?
2. Um classificador consegue identificar o autor de trechos nunca vistos durante o treinamento?
3. Quais características contribuem mais para a atribuição: vocabulário, pontuação, comprimento das frases, palavras funcionais ou temas?
4. As emoções estimadas variam de forma consistente entre autores e obras?
5. Textos gerados preservam sinais estilométricos suficientes para serem atribuídos ao corpus de origem?
6. Quanto do sinal observado pertence ao autor e quanto pode ser explicado pelo tradutor, pela obra ou pelo gênero?
7. Qual é o custo computacional desses experimentos em hardware doméstico?

## Hipóteses

### H1 — Quantidade de dados

O aumento do corpus produzirá melhora de loss, accuracy e coerência textual, mas com ganhos marginais decrescentes.

### H2 — Atribuição de autoria

Trechos reais poderão ser classificados por autor acima do nível de acaso de 25%, mesmo com modelos e recursos computacionais modestos.

### H3 — Sinais estilísticos

Frequências de palavras funcionais, pontuação, comprimento de frases e n-gramas de caracteres fornecerão sinais de autoria mais robustos que palavras temáticas isoladas.

### H4 — Geração textual

Textos gerados por modelos separados apresentarão sinais estilométricos mensuráveis do respectivo corpus, embora com menor distinção que os textos reais.

### H5 — Tradução

O tradutor será uma variável de confusão relevante. Obras traduzidas por Constance Garnett poderão apresentar maior proximidade entre si, independentemente do autor original.

## Corpus

| Autor | Obra 1 | Obra 2 | Obra 3 |
|---|---|---|---|
| Fyodor Dostoyevsky | Crime and Punishment | Notes from the Underground | The Brothers Karamazov |
| Leo Tolstoy | Anna Karenina | The Kreutzer Sonata and Other Stories | War and Peace |
| Joseph Conrad | Heart of Darkness | Lord Jim | The Secret Agent |
| Anton Chekhov | The Lady with the Dog and Other Stories | The Duel and Other Stories | The Black Monk and Other Stories |

Os IDs, tradutores, URLs e limites planejados estão registrados em `corpus_manifest.csv`.

## Unidade de análise

- Corpus por obra: até 200 mil caracteres.
- Corpus por autor: até 600 mil caracteres.
- Idioma: inglês.
- Segmentos para classificação: tamanhos fixos, definidos antes do experimento.
- Divisão de dados: por blocos contíguos ou capítulos, evitando que trechos quase idênticos apareçam em treino e teste.
- Divisão mais rigorosa: deixar uma obra inteira de cada autor fora do treinamento em um experimento adicional.

## Metodologia

### Fase 1 — Aquisição e preparação

1. Baixar os textos definidos no manifesto.
2. Remover cabeçalhos e licenças do Project Gutenberg.
3. Preservar pontuação, capitalização e parágrafos.
4. Registrar tamanho bruto, tamanho limpo, hash e tradutor.
5. Selecionar amostras distribuídas ao longo de cada obra.
6. Produzir relatório de qualidade do corpus.

### Fase 2 — Análise descritiva

Para cada obra e autor:

- número de caracteres, palavras e sentenças;
- tamanho médio e distribuição das sentenças;
- riqueza lexical;
- frequência de palavras funcionais;
- pontuação;
- n-gramas de caracteres e palavras;
- termos característicos;
- entidades e personagens mais frequentes.

### Fase 3 — Geração textual

- Arquitetura-base: Embedding + duas camadas LSTM + Dense.
- Mesmos hiperparâmetros para todos os autores.
- Seeds neutras e seeds específicas.
- Temperaturas controladas.
- Checkpoints e métricas por época.
- Comparação entre textos reais e gerados.

### Fase 4 — Atribuição de autoria

Baselines:

1. TF-IDF + regressão logística ou SVM.
2. N-gramas de caracteres + classificador linear.
3. Frequências estilométricas + Random Forest.
4. Rede neural recorrente.
5. Embeddings + classificador.

Métricas:

- accuracy;
- macro F1;
- matriz de confusão;
- precisão e recall por autor;
- validação cruzada quando aplicável.

### Fase 5 — Emoções e sentimentos

- Curvas emocionais por posição narrativa.
- Comparação de tristeza, medo, raiva, alegria, confiança, antecipação, surpresa e repulsa.
- Análise por livro e por autor.
- Leitura qualitativa dos trechos que produzem picos.
- Registro explícito das limitações de léxicos emocionais em textos literários.

### Fase 6 — Espaço estilístico

- Vetores estilométricos por segmento.
- PCA para análise linear.
- UMAP ou t-SNE apenas para visualização exploratória.
- Distâncias entre autores, obras e tradutores.
- Comparação entre textos reais e gerados.

## Controles experimentais

1. Mesmo idioma em todo o corpus.
2. Mesmo volume máximo por obra.
3. Mesma arquitetura e hiperparâmetros por autor.
4. Seeds aleatórias registradas.
5. Treino e teste separados por blocos ou capítulos.
6. Baseline aleatória de 25% para quatro autores.
7. Baselines clássicas antes dos modelos neurais.
8. Experimento específico para efeito do tradutor.
9. Resultados negativos e falhas preservados no repositório.
10. Distinção explícita entre observação quantitativa e interpretação literária.

## Resultados preliminares

Um primeiro modelo LSTM foi treinado com *Crime and Punishment*:

| Corpus | Épocas | Accuracy | Val. accuracy | Val. loss |
|---:|---:|---:|---:|---:|
| 50 mil caracteres | 3 | 42,38% | 43,34% | 1,9829 |
| 150 mil caracteres | 3 | 52,05% | 51,45% | 1,6329 |
| 300 mil caracteres | 3 | 54,24% | 55,35% | 1,4761 |

No estágio de 300 mil caracteres, a geração passou a reproduzir nomes como `Raskolnikov` e `Nastasya`, além de vocabulário narrativo relacionado a portas, escadas e diálogos. Isso constitui evidência preliminar de aprendizagem lexical e sequencial, não prova de compreensão emocional ou literária.

Um benchmark controlado com a mesma arquitetura e os mesmos dados mediu:

- CPU: 63,491 segundos.
- GTX 1660 Ti: 13,076 segundos.
- Aceleração observada: 4,86 vezes.

Uma baseline de atribuição de autoria com TF-IDF de n-gramas de caracteres e regressão logística atingiu 100% quando blocos dos mesmos livros estavam presentes nos splits. Em um controle mais rigoroso, deixando uma obra inteira de cada autor fora do treinamento e alternando as três obras, atingiu 91,67% de accuracy agregada e 91,64% de macro F1. A maior confusão ocorreu entre Dostoyevsky e Tolstoy, enquanto Conrad e Chekhov obtiveram 59 acertos em 60 segmentos cada.

## Limitações

- Os textos russos são traduções, não os originais.
- Um mesmo tradutor aparece em mais de um autor.
- Obras e gêneros têm extensões e estruturas diferentes.
- Sentimento lexical não equivale a emoção literária.
- Modelos geradores podem memorizar nomes e passagens sem aprender estilo abstrato.
- Accuracy de previsão de caracteres não mede qualidade literária.
- UMAP e t-SNE servem para exploração visual, não como prova isolada de separação estilística.
- Os resultados serão específicos ao corpus, às edições e ao pré-processamento escolhidos.

## Reprodutibilidade

O repositório deverá registrar:

- manifesto do corpus;
- hashes dos textos processados;
- scripts de download e limpeza;
- configuração do ambiente;
- seeds;
- hiperparâmetros;
- logs completos;
- checkpoints excluídos do Git quando forem grandes;
- tabelas e imagens derivadas;
- resultados positivos e negativos.

## Contribuições esperadas

1. Pipeline reproduzível de baixo custo para análise literária computacional.
2. Comparação controlada entre quatro autores e doze obras.
3. Estudo do efeito da quantidade de dados em uma LSTM pequena.
4. Integração de geração, estilometria, emoções e atribuição de autoria.
5. Discussão explícita do papel das traduções.
6. Demonstração de pesquisa acessível em hardware doméstico antigo.

## Referências iniciais

- Kim Evgeny et al. *A Survey on Sentiment and Emotion Analysis for Computational Literary Studies*. https://arxiv.org/abs/1808.03137
- Tikhonov Alexey e Yamshchikov Ivan. *Assessing the Stylistic Properties of Neurally Generated Text in Authorship Attribution*. https://arxiv.org/abs/1708.05536
- *Computational hermeneutics of emotion: a comparative study of emotional landscapes in Dostoevsky's novel Crime and Punishment*. https://www.nature.com/articles/s41599-024-03955-w

## Próxima etapa

Implementar e validar o downloader/limpador em apenas uma obra: *Notes from the Underground*. O pipeline será expandido para os demais livros somente depois de validar título, idioma, marcadores, tamanho, hash e amostragem distribuída.
