from __future__ import annotations

import pathlib
import sys

from rich import print

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.config import (
    OLLAMA_EMBED_MODEL,
    OLLAMA_HOST,
    QDRANT_API_KEY,
    QDRANT_CA_CERT,
    QDRANT_CHECK_COMPATIBILITY,
    QDRANT_COLLECTION,
    QDRANT_MODE,
    QDRANT_PATH,
    QDRANT_TLS_VERIFY,
    QDRANT_URL,
)
from src.ollama_client import OllamaClient
from src.qdrant_index import QdrantIndex


DOCS = [
    {
        "id": 1,
        "title": "Qdrant là gì?",
        "text": "Qdrant là một vector database để lưu embedding vectors và tìm kiếm tương tự (similarity search).",
    },
    {
        "id": 2,
        "title": "Ollama dùng để làm gì?",
        "text": "Ollama giúp chạy LLM/embedding model local và cung cấp HTTP API để inference.",
    },
    {
        "id": 3,
        "title": "RAG là gì?",
        "text": "RAG (Retrieval-Augmented Generation) kết hợp retrieval từ vector DB với LLM để trả lời có ngữ cảnh.",
    },
]


def main() -> None:
    if QDRANT_MODE == "local":
        print(f"[bold]Qdrant (local):[/bold] path={QDRANT_PATH}")
        index = QdrantIndex(url=None, path=QDRANT_PATH, collection=QDRANT_COLLECTION, api_key=None)
    else:
        print(f"[bold]Qdrant (remote):[/bold] {QDRANT_URL}")
        tls_verify = QDRANT_CA_CERT.strip() or QDRANT_TLS_VERIFY
        index = QdrantIndex(
            url=QDRANT_URL,
            path=None,
            collection=QDRANT_COLLECTION,
            api_key=(QDRANT_API_KEY or None),
            tls_verify=tls_verify,
            check_compatibility=QDRANT_CHECK_COMPATIBILITY,
        )
    print(f"[bold]Collection:[/bold] {QDRANT_COLLECTION}")

    ollama = OllamaClient(host=OLLAMA_HOST)

    # Determine embedding dimension dynamically (so collection size always matches)
    probe = ollama.embed_one(OLLAMA_EMBED_MODEL, "dimension probe")
    dim = len(probe)
    print(f"[bold]Embedding dim:[/bold] {dim}")

    print("[bold]Recreate collection...[/bold]")
    index.recreate_collection(vector_size=dim)

    texts = [d["text"] for d in DOCS]
    print("[bold]Embedding docs...[/bold]")
    embs = ollama.embed_many(OLLAMA_EMBED_MODEL, texts)

    ids = [d["id"] for d in DOCS]
    payloads = [{"doc_id": d["id"], "title": d["title"], "text": d["text"]} for d in DOCS]
    print("[bold]Upsert...[/bold]")
    index.upsert_texts(ids=ids, embeddings=embs, payloads=payloads)

    print("[green]Done.[/green]")


if __name__ == "__main__":
    main()


