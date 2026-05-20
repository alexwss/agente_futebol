import pytest

_ENV_VARS = [
    "LM_STUDIO_BASE_URL",
    "LM_STUDIO_API_KEY",
    "EMBEDDING_MODEL",
    "LLM_MODEL",
    "PDF_PATH",
    "CHROMA_DIR",
]


@pytest.fixture(autouse=True)
def isolate_env(monkeypatch):
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)
