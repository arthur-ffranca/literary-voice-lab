from pathlib import Path
from shutil import copy2

from docx import Document


SOURCE = Path(r"C:\Users\otavi\Downloads\nota_pesquisa_abnt_capa_sumario_apendice.docx")
TARGET = Path(r"C:\Users\otavi\OneDrive\Documentos\RAG + CAG + MCP\gpu-tensorflow-benchmark\nota_pesquisa_estruturada.docx")


def add_before(paragraph, text, style):
    new = paragraph.insert_paragraph_before(text)
    new.style = style
    return new


copy2(SOURCE, TARGET)
doc = Document(TARGET)

# Replace the manually maintained summary with the new research structure.
summary_start = next(i for i, p in enumerate(doc.paragraphs) if p.text.strip() == "SUMÁRIO")
summary_end = next(i for i, p in enumerate(doc.paragraphs) if p.text.strip().startswith("1. INTRODUÇÃO"))
summary_items = [
    "1 APRESENTAÇÃO DO PROJETO",
    "2 PROBLEMA, OBJETIVOS E HIPÓTESES",
    "3 CORPUS, EDIÇÕES E CONTROLES BIBLIOGRÁFICOS",
    "4 INFRAESTRUTURA E METODOLOGIA COMPUTACIONAL",
    "4.1 Ambiente Linux, GPU e reprodutibilidade",
    "4.2 Preparação do corpus e segmentação",
    "4.3 Atribuição de autoria e validação por obra não vista",
    "4.4 Experimentos de ablação e seus limites",
    "5 RESULTADOS GERAIS",
    "5.1 Atribuição de autoria no corpus de doze obras",
    "5.2 Pontuação, diálogo e palavras funcionais",
    "5.3 Contexto russo, nomes próprios e vieses editoriais",
    "6 ESTUDOS DE CASO: TRADUÇÃO E VOZ LITERÁRIA",
    "6.1 A Sonata a Kreutzer: escalada passional",
    "6.2 Crime e Castigo: culpa e cerco mental",
    "6.3 Memórias do Subsolo: recusa, humilhação e isolamento",
    "7 LIMITAÇÕES METODOLÓGICAS E POSSIBILIDADES DE PESQUISA",
    "8 OBJETIVO DO CONTATO ACADÊMICO",
    "REFERÊNCIAS",
    "APÊNDICE A - Ambiente, GPU e execução reproduzível",
    "APÊNDICE B - Resultados completos de autoria",
    "APÊNDICE C - Gráficos e matrizes dos estudos de caso",
    "APÊNDICE D - Auditoria de traduções e edições",
]
for paragraph in doc.paragraphs[summary_start + 1:summary_end]:
    paragraph.text = ""
for offset, item in enumerate(summary_items):
    if summary_start + 1 + offset < summary_end:
        paragraph = doc.paragraphs[summary_start + 1 + offset]
        paragraph.text = item
        paragraph.style = "Sumario 2" if item.startswith(("4.", "5.", "6.")) else "Sumario 1"
    else:
        paragraph = doc.paragraphs[summary_end - 1].insert_paragraph_before(item)
        paragraph.style = "Sumario 2" if item.startswith(("4.", "5.", "6.")) else "Sumario 1"

# Rename existing content sections and insert structural placeholders where the
# current draft has not yet received prose.
for paragraph in doc.paragraphs:
    text = paragraph.text.strip()
    if text == "1. INTRODUÇÃO":
        paragraph.text = "1 APRESENTAÇÃO DO PROJETO"
    elif text == "2. CORPUS E METODOLOGIA":
        paragraph.text = "3 CORPUS, EDIÇÕES E CONTROLES BIBLIOGRÁFICOS"
    elif text == "3. RESULTADOS PRELIMINARES":
        paragraph.text = "5 RESULTADOS GERAIS"
    elif text == "3.1 Impacto da pontuação":
        paragraph.text = "5.2 Pontuação, diálogo e palavras funcionais"
    elif text == "3.2 Diálogo e narração":
        paragraph.text = "5.2.1 Diálogo e narração"
    elif text == "3.3 Eixos narrativos entre traduções":
        paragraph.text = "6.2 Crime e Castigo: culpa e cerco mental"
    elif text == "4. LIMITAÇÕES E PRÓXIMOS PASSOS":
        paragraph.text = "7 LIMITAÇÕES METODOLÓGICAS E POSSIBILIDADES DE PESQUISA"
    elif text == "5. OBJETIVO DO CONTATO ACADÊMICO":
        paragraph.text = "8 OBJETIVO DO CONTATO ACADÊMICO"
    elif text == "APÊNDICE A – EIXOS NARRATIVOS ENTRE TRADUÇÕES":
        paragraph.text = "APÊNDICE C - GRÁFICOS E MATRIZES DOS ESTUDOS DE CASO"

anchor = next(p for p in doc.paragraphs if p.text.strip().startswith("3 CORPUS"))
add_before(anchor, "2 PROBLEMA, OBJETIVOS E HIPÓTESES", "Heading 1")
add_before(anchor, "4 INFRAESTRUTURA E METODOLOGIA COMPUTACIONAL", "Heading 1")
add_before(anchor, "4.1 Ambiente Linux, GPU e reprodutibilidade", "Heading 2")
add_before(anchor, "4.2 Preparação do corpus e segmentação", "Heading 2")
add_before(anchor, "4.3 Atribuição de autoria e validação por obra não vista", "Heading 2")
add_before(anchor, "4.4 Experimentos de ablação e seus limites", "Heading 2")

doc.save(TARGET)
print(TARGET)
