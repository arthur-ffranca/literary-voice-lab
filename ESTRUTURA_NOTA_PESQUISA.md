# Estrutura proposta - nota de pesquisa

## Título

**Entre o autor e o tradutor: deep learning aplicado à identificação de autoria e à análise de traduções literárias**

## Sumário proposto

1. APRESENTAÇÃO DO PROJETO  
2. PROBLEMA, OBJETIVOS E HIPÓTESES  
3. CORPUS, EDIÇÕES E CONTROLES BIBLIOGRÁFICOS  
4. INFRAESTRUTURA E METODOLOGIA COMPUTACIONAL  
   4.1 Ambiente Linux, GPU e reprodutibilidade  
   4.2 Preparação do corpus e segmentação  
   4.3 Atribuição de autoria e validação por obra não vista  
   4.4 Experimentos de ablação e seus limites  
5. RESULTADOS GERAIS  
   5.1 Atribuição de autoria no corpus de doze obras  
   5.2 Pontuação, diálogo e palavras funcionais  
   5.3 Contexto russo, nomes próprios e vieses editoriais  
6. ESTUDOS DE CASO: TRADUÇÃO E VOZ LITERÁRIA  
   6.1 *A Sonata a Kreutzer*: escalada passional  
   6.2 *Crime e Castigo*: culpa e cerco mental  
   6.3 *Memórias do Subsolo*: recusa, humilhação e isolamento  
7. LIMITAÇÕES METODOLÓGICAS E POSSIBILIDADES DE PESQUISA  
8. OBJETIVO DO CONTATO ACADÊMICO  
REFERÊNCIAS  
APÊNDICE A - Ambiente, GPU e execução reproduzível  
APÊNDICE B - Resultados completos de autoria  
APÊNDICE C - Gráficos e matrizes dos estudos de caso  
APÊNDICE D - Auditoria de traduções e edições  

## Função de cada seção

### 1. Apresentação do projeto

Apresentar a origem do experimento e a passagem de um teste de deep learning
para uma investigação interdisciplinar sobre autoria, tradução e voz literária.

### 2. Problema, objetivos e hipóteses

Explicitar a pergunta central: o modelo identifica o autor, o tradutor, a
edição ou uma combinação desses fatores? Separar objetivo geral, objetivos
específicos e hipóteses já testadas.

### 3. Corpus, edições e controles bibliográficos

Descrever as doze obras do corpus inicial e a auditoria que registra autor,
tradutor, editora, ano, edição, obra isolada ou coletânea e material editorial
excluído.

### 4. Infraestrutura e metodologia computacional

Explicar, sem excessos técnicos, o ambiente Linux/WSL, a validação da GPU, o
pré-processamento, a segmentação, o classificador e a validação por livro não
visto. Os detalhes de comandos e telas ficam no Apêndice A.

### 5. Resultados gerais

Apresentar apenas os resultados que respondem à pergunta principal: autoria
fora da obra treinada, efeito pequeno de nomes/contexto russo, efeito forte de
pontuação e persistência de sinal em palavras funcionais.

### 6. Estudos de caso

Transformar os resultados em leitura: cada obra tem uma pergunta própria,
uma comparação controlada de tradução quando disponível e uma interpretação
que não reduz literatura a frequência de palavras.

### 7. Limitações e possibilidades

Separar claramente o que os resultados mostram do que ainda precisa de
anotação humana, corpus paralelo, comparação com outras traduções e diálogo
com especialistas de Letras e Tradução.

### 8. Objetivo do contato acadêmico

Convidar o leitor a avaliar a consistência metodológica e a pertinência de uma
pesquisa interdisciplinar, sem apresentar o documento como estudo conclusivo.

## Regra editorial

O corpo do documento apresenta perguntas, método, resultados e interpretação.
Evidências técnicas extensas - prints, comandos, matrizes completas, tabelas
detalhadas e gráficos adicionais - ficam sempre nos apêndices.
