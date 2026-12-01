"""Central configuration: paths, model names and environment variables."""
import os
from pathlib import Path

from dotenv import load_dotenv

# --- Paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "index"

FICHES_PATH = PROCESSED_DIR / "fiches.json"   # one cleaned record per job sheet
CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"  # one line per searchable chunk

# --- Corpus selection ----------------------------------------------------------
# ROME "grands domaines" kept in the corpus:
#   M = Support à l'entreprise (IT, HR, finance, communication...)
#   K = Services à la personne et à la collectivité (social, health, security, teaching...)
DOMAINS = ["M", "K"]
ROME_ZIP_URL = "https://api.francetravail.fr/api-nomenclatureemploi/v1/open-data/json"

# --- Models --------------------------------------------------------------------
load_dotenv(ROOT / ".env")

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

# Two backends share the same OpenAI-compatible client, only the URL changes.
BACKENDS = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key": os.getenv("OPENROUTER_API_KEY", ""),
        "model": os.getenv("OPENROUTER_MODEL", "mistralai/mistral-small-3.2-24b-instruct"),
    },
    "ollama": {
        "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        "api_key": "ollama",  # Ollama ignores the key but the client needs one
        "model": os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
    },
}
# Local first: without an OpenRouter key, everything runs on Ollama.
HAS_API_KEY = bool(BACKENDS["openrouter"]["api_key"])
DEFAULT_BACKEND = os.getenv("LLM_BACKEND") or ("openrouter" if HAS_API_KEY else "ollama")

# The judge must be a different model from the one being evaluated.
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-4o-mini")

# --- Retrieval / agent settings -------------------------------------------------
TOP_K = 5            # chunks given to the LLM
CANDIDATES = 30      # chunks kept by each retriever before fusion / reranking
MAX_AGENT_STEPS = 5  # max tool-calling rounds before we force an answer
