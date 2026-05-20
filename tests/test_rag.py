from unittest.mock import MagicMock, patch
from langchain_core.messages import AIMessage
import rag


def test_criar_llm_usa_config():
    with patch("rag.ChatOpenAI") as mock_cls, \
         patch("rag.BASE_URL", "http://test:1234/v1"), \
         patch("rag.API_KEY", "test-key"), \
         patch("rag.LLM_MODEL", "test-model"):
        rag.criar_llm()

    mock_cls.assert_called_once_with(
        openai_api_base="http://test:1234/v1",
        openai_api_key="test-key",
        model="test-model",
    )


def test_criar_llm_retorna_instancia():
    mock_instance = MagicMock()
    with patch("rag.ChatOpenAI", return_value=mock_instance):
        resultado = rag.criar_llm()
    assert resultado is mock_instance


def test_criar_qa_chain_retorna_callable():
    llm = MagicMock()
    retriever = MagicMock()
    chain = rag.criar_qa_chain(llm, retriever)
    assert callable(chain)


def test_criar_qa_chain_retorna_resultado_e_sources():
    mock_doc = MagicMock()
    mock_doc.page_content = "Regra do futebol."

    retriever = MagicMock()
    retriever.invoke.return_value = [mock_doc]

    llm = MagicMock()
    llm.return_value = AIMessage(content="Resposta gerada.")

    chain = rag.criar_qa_chain(llm, retriever)
    resultado = chain("O que é pênalti?")

    assert "result" in resultado
    assert "source_documents" in resultado
    assert resultado["source_documents"] == [mock_doc]


def test_criar_qa_chain_chama_retriever_com_a_pergunta():
    retriever = MagicMock()
    retriever.invoke.return_value = []

    llm = MagicMock()
    llm.return_value = AIMessage(content="ok")

    chain = rag.criar_qa_chain(llm, retriever)
    chain("Regra do lateral?")

    retriever.invoke.assert_called_once_with("Regra do lateral?")
