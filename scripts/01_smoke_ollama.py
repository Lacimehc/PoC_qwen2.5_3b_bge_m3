from __future__ import annotations

import pathlib
import sys

from rich import print

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.config import OLLAMA_EMBED_MODEL, OLLAMA_HOST, OLLAMA_LLM_MODEL
from src.ollama_client import OllamaClient


def main() -> None:
    ollama = OllamaClient(host=OLLAMA_HOST)

    print(f"[bold]Ollama host:[/bold] {OLLAMA_HOST}")
    print(f"[bold]LLM model:[/bold] {OLLAMA_LLM_MODEL}")
    print(f"[bold]Embed model:[/bold] {OLLAMA_EMBED_MODEL}")

    # Chat smoke test
    ans = ollama.chat(
        model=OLLAMA_LLM_MODEL,
        messages=[
            {"role": "system", "content": "Bạn là trợ lý ngắn gọn."},
            {"role": "user", "content": "Trả lời đúng 1 câu: Vector database Qdrant là gì?"},
        ],
    )
    print("\n[bold]LLM answer:[/bold]")
    print(ans)

    # Embedding smoke test
    vec = ollama.embed_one(OLLAMA_EMBED_MODEL, "hello world")
    print("\n[bold]Embedding:[/bold]")
    print(f"dim={len(vec)} head={vec[:3]}")


if __name__ == "__main__":
    main()


