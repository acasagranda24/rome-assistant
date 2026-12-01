"""Central configuration: paths, model names and environment variables."""
import os
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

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
_DOTENV = dotenv_values(ROOT / ".env")  # what the .env file itself contains
load_dotenv(ROOT / ".env")

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

# Every backend is reached with the same OpenAI-compatible client: only the URL, key and model change.
def _key(name: str) -> str:
    """Read an API key, ignoring the placeholders of .env.example ("sk-or-...", "sk-...", "sk-ant-...")."""
    value = os.getenv(name, "").strip()
    return "" if value.endswith("...") else value


BACKENDS = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key": _key("OPENROUTER_API_KEY"),
        "model": os.getenv("OPENROUTER_MODEL", "mistralai/mistral-small-3.2-24b-instruct"),
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "api_key": _key("OPENAI_API_KEY"),
        "model": os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
    },
    "anthropic": {
        "base_url": "https://api.anthropic.com/v1/",  # Anthropic's OpenAI-compatible endpoint
        "api_key": _key("ANTHROPIC_API_KEY"),
        "model": os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5"),
    },
    "ollama": {
        "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        "api_key": "ollama",  # Ollama ignores the key but the client needs one
        "model": os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
    },
}
API_BACKENDS = ["openrouter", "openai", "anthropic"]  # order of preference
KEY_NAMES = {"openrouter": "OPENROUTER_API_KEY", "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}


def key_source(backend: str) -> str:
    """Where a key comes from: the .env file, or a variable already exported in the terminal."""
    name = KEY_NAMES.get(backend)
    if not name:
        return "no key needed"
    return f"{name} from .env" if _DOTENV.get(name) == os.getenv(name) else f"{name} from the terminal environment"
AVAILABLE_APIS = [b for b in API_BACKENDS if BACKENDS[b]["api_key"]]
HAS_API_KEY = bool(AVAILABLE_APIS)

# The first API whose key is in .env, otherwise the local model (local first).
DEFAULT_BACKEND = os.getenv("LLM_BACKEND") or (AVAILABLE_APIS[0] if AVAILABLE_APIS else "ollama")
if DEFAULT_BACKEND in API_BACKENDS and DEFAULT_BACKEND not in AVAILABLE_APIS:
    # LLM_BACKEND asks for an API whose key is missing: run locally instead of crashing.
    print(f"WARNING: LLM_BACKEND={DEFAULT_BACKEND} but {KEY_NAMES[DEFAULT_BACKEND]} is missing: using Ollama.")
    DEFAULT_BACKEND = "ollama"

# The judge must come from another model family than the assistant (avoids self-preference).
# By default eval/run_eval.py takes the first available judge of another family, in this order.
JUDGE_MODELS = {"openrouter": "openai/gpt-4o-mini", "openai": "gpt-4.1-mini",
                "anthropic": "claude-haiku-5-5", "ollama": "llama3.1:8b"}
JUDGE_BACKEND = os.getenv("JUDGE_BACKEND")  # None = automatic choice
JUDGE_MODEL = os.getenv("JUDGE_MODEL")      # None = JUDGE_MODELS[backend]

# --- Retrieval / agent settings -------------------------------------------------
TOP_K = 5            # chunks given to the LLM
CANDIDATES = 30      # chunks kept by each retriever before fusion / reranking
MAX_AGENT_STEPS = 5  # max tool-calling rounds before we force an answer
