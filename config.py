import os
from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
API_KEY = os.getenv("LM_STUDIO_API_KEY", "lm-studio")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-nomic-embed-text-v1.5")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen/qwen3.5-9b")
PDF_PATH = os.getenv("PDF_PATH", "pdf/Regras_do_Jogo_2023_24.pdf")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_regra_futebol")
