from __future__ import annotations

import os

from dotenv import load_dotenv


load_dotenv()


def env(name: str, default: str | None = None) -> str:
    val = os.getenv(name, default)
    if val is None or val == "":
        raise RuntimeError(f"Missing required env var: {name}")
    return val


def env_bool(name: str, default: str = "false") -> bool:
    raw = os.getenv(name, default).strip().lower()
    return raw in {"1", "true", "yes", "y", "on"}


OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:3b")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3")

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "demo_docs")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
QDRANT_TLS_VERIFY = env_bool("QDRANT_TLS_VERIFY", "true")
QDRANT_CA_CERT = os.getenv("QDRANT_CA_CERT", "")
QDRANT_CHECK_COMPATIBILITY = env_bool("QDRANT_CHECK_COMPATIBILITY", "true")

# If you don't run Qdrant server (e.g., no Docker), you can run Qdrant in local mode
# using qdrant-client's embedded storage:
# - set QDRANT_MODE=local
# - optional: set QDRANT_PATH=./qdrant_local
QDRANT_MODE = os.getenv("QDRANT_MODE", "remote")  # "remote" | "local"
QDRANT_PATH = os.getenv("QDRANT_PATH", "qdrant_local")


