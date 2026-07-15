# TensorFlow GPU Benchmark - GTX 1660 Ti no WSL2

Teste reproduzível de treinamento de uma RNN/LSTM com TensorFlow no Ubuntu via WSL2.

O próximo estágio expande o estudo para quatro autores e doze obras. Consulte [`CORPUS.md`](CORPUS.md) e [`corpus_manifest.csv`](corpus_manifest.csv).

Os datasets segmentados estão descritos em [`dataset_manifest.csv`](dataset_manifest.csv), com vocabulário compartilhado em [`global_vocabulary.json`](global_vocabulary.json).

A formulação acadêmica inicial está em [`RESEARCH_PROPOSAL.md`](RESEARCH_PROPOSAL.md).

Os primeiros quatro modelos autorais foram concluídos. Consulte [`AUTHOR_RESULTS.md`](AUTHOR_RESULTS.md), [`author_model_summary.csv`](author_model_summary.csv) e [`author_epoch_metrics.csv`](author_epoch_metrics.csv).

A baseline de atribuição alcançou 100% no split por blocos e 91,67% no teste rigoroso deixando obras inteiras de fora. Consulte [`AUTHORSHIP_RESULTS.md`](AUTHORSHIP_RESULTS.md).

## Comparação consolidada

| Corpus | Épocas | Tempo total | Média/época | Accuracy | Val. accuracy | Val. loss | Evolução textual |
|---:|---:|---:|---:|---:|---:|---:|---|
| 10 mil | 1 | teste inicial | — | — | — | — | Fragmentos isolados e palavras inventadas |
| 50 mil | 3 | 109 s | 36,3 s | 42,38% | 43,34% | 1,9829 | Estrutura de frase, pontuação e palavras reais |
| 150 mil | 3 | 374 s | 124,7 s | 52,05% | 51,45% | 1,6329 | Padrões mais longos e maior coerência |
| **300 mil** | **3** | **765 s** | **255,0 s** | **54,24%** | **55,35%** | **1,4761** | Nomes de personagens e vocabulário das cenas |

Os dados também estão disponíveis em formato reutilizável em [`experiments.csv`](experiments.csv).

### Ganho observado

| Comparação | Val. accuracy | Variação | Val. loss | Variação |
|---|---:|---:|---:|---:|
| 50k → 150k | 43,34% → 51,45% | **+8,11 p.p.** | 1,9829 → 1,6329 | **−17,65%** |
| 150k → 300k | 51,45% → 55,35% | **+3,90 p.p.** | 1,6329 → 1,4761 | **−9,60%** |
| 50k → 300k | 43,34% → 55,35% | **+12,01 p.p.** | 1,9829 → 1,4761 | **−25,56%** |

## Ambiente validado

- GPU: NVIDIA GeForce GTX 1660 Ti with Max-Q Design
- VRAM física: 6 GB
- Driver NVIDIA: 610.62
- TensorFlow: 2.21.0
- Python: 3.12.13
- Ambiente: `/home/otavi/venvs/dl-gpu-py312`
- GPU disponível para o TensorFlow: `/physical_device:GPU:0`
- Memória disponibilizada pelo TensorFlow: aproximadamente 4.078 MB

## Resultado

| Época | Tempo | ms/step | Accuracy | Loss | Val. accuracy | Val. loss |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 40 s | 32 | 0,2633 | 2,6716 | 0,3373 | 2,3579 |
| 2 | 34 s | 28 | 0,3688 | 2,1754 | 0,3926 | 2,1356 |
| 3 | 35 s | 28 | 0,4238 | 1,9668 | 0,4334 | 1,9829 |

Tempo médio por época: **36,3 segundos**. O treinamento completo levou aproximadamente **109 segundos**, sem contar download, preparação e geração de texto.

## Configuração do treinamento

- Corpus: *Crime and Punishment*, Project Gutenberg eBook 2554
- Caracteres usados: 50.000
- Sequências: 49.949 de comprimento 50
- Caracteres únicos: 75
- Embedding: 96
- LSTM: duas camadas de 256 unidades
- Batch size: 32
- Épocas: 3

## Executar

Ative o ambiente e exponha as bibliotecas NVIDIA instaladas no venv:

```bash
source /home/otavi/venvs/dl-gpu-py312/bin/activate
export LD_LIBRARY_PATH=$(find "$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia" -mindepth 2 -maxdepth 2 -type d -name lib | paste -sd:)
python train_crime_castigo_gpu.py
```

O script salva o modelo final como `modelo_crime_castigo.keras`, o melhor checkpoint como `melhor_modelo_crime_castigo.keras` e o vocabulário como `char_mapping.pkl`.

## Evidências

Os prints ficam em [`screenshots/`](screenshots/), e as métricas completas estão em [`results.txt`](results.txt).

## Evolução textual

O teste ampliado para 150 mil caracteres e 3 épocas alcançou **52,05% de accuracy** e **51,45% de validation accuracy**. A comparação qualitativa usando a seed `Raskolnikov` está registrada em [`text-evolution.txt`](text-evolution.txt).

| Época (150k) | Tempo | ms/step | Accuracy | Loss | Val. accuracy | Val. loss |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 126 s | 34 | 0,3617 | 2,2482 | 0,4419 | 1,8788 |
| 2 | 123 s | 33 | 0,4765 | 1,7746 | 0,4899 | 1,7023 |
| 3 | 125 s | 33 | 0,5205 | 1,6094 | 0,5145 | 1,6329 |

![Evolução textual](screenshots/text-evolution-300k.png)

### Teste com 300 mil caracteres

| Época (300k) | Tempo | ms/step | Accuracy | Loss | Val. accuracy | Val. loss |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 260 s | 35 | 0,4080 | 2,0459 | 0,4858 | 1,7209 |
| 2 | 254 s | 34 | 0,5087 | 1,6346 | 0,5343 | 1,5432 |
| 3 | 251 s | 33 | 0,5424 | 1,5087 | 0,5535 | 1,4761 |

O texto passou a reproduzir nomes e elementos do romance, incluindo `Nastasya`, escadas, portas e estruturas de diálogo.

## CPU versus GPU

Benchmark controlado com a mesma rede, dados determinísticos, 10 mil sequências e 1 época:

| Dispositivo | Tempo | ms/step | Loss |
|---|---:|---:|---:|
| CPU | 63,491 s | 202,845 | 4,3585 |
| GTX 1660 Ti | 13,076 s | 41,775 | 4,3585 |

**A GPU foi 4,86× mais rápida.** Consulte [`cpu-gpu-benchmark.txt`](cpu-gpu-benchmark.txt) e [`benchmark_cpu_gpu.py`](benchmark_cpu_gpu.py) para reproduzir.

![Benchmark CPU versus GPU](screenshots/cpu-vs-gpu.png)
