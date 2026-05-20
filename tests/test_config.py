import importlib
import config


def test_defaults(monkeypatch):
    importlib.reload(config)
    assert config.BASE_URL == "http://localhost:1234/v1"
    assert config.API_KEY == "lm-studio"
    assert config.EMBEDDING_MODEL == "text-embedding-nomic-embed-text-v1.5"
    assert config.LLM_MODEL == "qwen/qwen3.5-9b"
    assert config.PDF_PATH == "pdf/Regras_do_Jogo_2023_24.pdf"
    assert config.CHROMA_DIR == "./chroma_regra_futebol"


def test_custom_base_url(monkeypatch):
    monkeypatch.setenv("LM_STUDIO_BASE_URL", "http://myserver:5678/v1")
    importlib.reload(config)
    assert config.BASE_URL == "http://myserver:5678/v1"


def test_custom_api_key(monkeypatch):
    monkeypatch.setenv("LM_STUDIO_API_KEY", "minha-chave")
    importlib.reload(config)
    assert config.API_KEY == "minha-chave"


def test_custom_models(monkeypatch):
    monkeypatch.setenv("EMBEDDING_MODEL", "outro-embedding")
    monkeypatch.setenv("LLM_MODEL", "outro-llm")
    importlib.reload(config)
    assert config.EMBEDDING_MODEL == "outro-embedding"
    assert config.LLM_MODEL == "outro-llm"


def test_custom_paths(monkeypatch):
    monkeypatch.setenv("PDF_PATH", "docs/outro.pdf")
    monkeypatch.setenv("CHROMA_DIR", "./outro_chroma")
    importlib.reload(config)
    assert config.PDF_PATH == "docs/outro.pdf"
    assert config.CHROMA_DIR == "./outro_chroma"
