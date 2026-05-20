from types import SimpleNamespace
from display import exibir_resposta


def _doc(source="arquivo.pdf", page=5, content="texto do trecho"):
    doc = SimpleNamespace()
    doc.metadata = {"source": source, "page": page}
    doc.page_content = content
    return doc


def test_imprime_resultado(capsys):
    exibir_resposta({"result": "Resposta do modelo.", "source_documents": []})
    assert "Resposta do modelo." in capsys.readouterr().out


def test_imprime_fonte_e_pagina(capsys):
    exibir_resposta({"result": "R", "source_documents": [_doc("pdf/Regras.pdf", 10, "Regra.")]})
    out = capsys.readouterr().out
    assert "pdf/Regras.pdf" in out
    assert "10" in out
    assert "Regra." in out


def test_fallback_sem_metadata(capsys):
    doc = SimpleNamespace()
    doc.metadata = {}
    doc.page_content = "conteúdo"
    exibir_resposta({"result": "OK", "source_documents": [doc]})
    out = capsys.readouterr().out
    assert "Desconhecida" in out
    assert "N/A" in out


def test_numera_multiplos_documentos(capsys):
    docs = [_doc(content=f"trecho {i}") for i in range(1, 3)]
    exibir_resposta({"result": "R", "source_documents": docs})
    out = capsys.readouterr().out
    assert "[1]" in out
    assert "[2]" in out
