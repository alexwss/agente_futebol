from unittest.mock import MagicMock, patch
import indexer


def test_obter_vectorstore_carrega_existente(tmp_path, monkeypatch):
    (tmp_path / "chroma.sqlite3").touch()
    monkeypatch.setattr(indexer, "CHROMA_DIR", str(tmp_path))

    mock_vs = MagicMock()
    mock_vs._collection.count.return_value = 42

    with patch("indexer.Chroma", return_value=mock_vs), \
         patch("indexer._indexar_pdf") as mock_pdf:
        resultado = indexer.obter_vectorstore()

    mock_pdf.assert_not_called()
    assert resultado is mock_vs


def test_obter_vectorstore_reindexar_quando_colecao_vazia(tmp_path, monkeypatch):
    (tmp_path / "chroma.sqlite3").touch()
    monkeypatch.setattr(indexer, "CHROMA_DIR", str(tmp_path))

    mock_vs_vazio = MagicMock()
    mock_vs_vazio._collection.count.return_value = 0
    novo_vs = MagicMock()

    with patch("indexer.Chroma", return_value=mock_vs_vazio), \
         patch("indexer._indexar_pdf", return_value=novo_vs) as mock_pdf:
        resultado = indexer.obter_vectorstore()

    mock_pdf.assert_called_once()
    assert resultado is novo_vs


def test_obter_vectorstore_indexa_sem_sqlite(tmp_path, monkeypatch):
    monkeypatch.setattr(indexer, "CHROMA_DIR", str(tmp_path))
    novo_vs = MagicMock()

    with patch("indexer._indexar_pdf", return_value=novo_vs) as mock_pdf:
        resultado = indexer.obter_vectorstore()

    mock_pdf.assert_called_once()
    assert resultado is novo_vs


def test_indexar_pdf_divide_em_chunks_e_salva(tmp_path, monkeypatch):
    monkeypatch.setattr(indexer, "PDF_PATH", "fake.pdf")
    monkeypatch.setattr(indexer, "CHROMA_DIR", str(tmp_path))

    mock_doc = MagicMock()
    mock_vs = MagicMock()

    with patch("indexer.PyPDFLoader") as mock_loader_cls, \
         patch("indexer.RecursiveCharacterTextSplitter") as mock_splitter_cls, \
         patch("indexer.Chroma.from_documents", return_value=mock_vs) as mock_from_docs:
        mock_loader_cls.return_value.load.return_value = [mock_doc] * 5
        mock_splitter_cls.return_value.split_documents.return_value = [mock_doc] * 20

        resultado = indexer._indexar_pdf()

    chunks_enviados = mock_from_docs.call_args.kwargs.get(
        "documents", mock_from_docs.call_args.args[0] if mock_from_docs.call_args.args else []
    )
    assert len(chunks_enviados) == 20
    assert resultado is mock_vs
