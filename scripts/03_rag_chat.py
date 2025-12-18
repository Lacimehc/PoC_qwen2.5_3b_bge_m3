from __future__ import annotations

import argparse
import pathlib
import sys

from rich import print

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.config import (
    OLLAMA_EMBED_MODEL,
    OLLAMA_HOST,
    OLLAMA_LLM_MODEL,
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


def label_from_payload(payload: dict) -> str:
    # Demo docs
    title = (payload.get("title") or "").strip()
    if title:
        return title
    # CSV ingestion docs
    source = (payload.get("source_file") or "").strip()
    row_num = payload.get("row_num")
    chunk = payload.get("chunk")
    if source:
        base = pathlib.Path(source).name
        suffix = ""
        if row_num is not None:
            suffix += f":row={row_num}"
        if chunk is not None:
            suffix += f":chunk={chunk}"
        return base + suffix
    return "(no-title)"


def build_context(results, *, max_chars_per_chunk: int = 1600) -> str:
    chunks: list[str] = []
    for i, r in enumerate(results, start=1):
        payload = r.payload or {}
        text = (payload.get("text") or "").strip()
        if max_chars_per_chunk > 0 and len(text) > max_chars_per_chunk:
            text = text[:max_chars_per_chunk].rstrip() + "…"
        score = getattr(r, "score", None)
        label = label_from_payload(payload)
        chunks.append(f"[{i}] score={score:.4f} source={label}\n{text}".strip())
    return "\n\n".join(chunks)


def main() -> None:
    ap = argparse.ArgumentParser(description="RAG chat: embed query -> Qdrant search -> answer with Ollama chat model.")
    ap.add_argument("question", help="Question to ask")
    ap.add_argument("--k", type=int, default=3, help="Top-k retrieval (default: 3)")
    ap.add_argument("--show-context", action="store_true", help="Print retrieved context chunks")
    ap.add_argument("--collection", default=QDRANT_COLLECTION, help=f"Override collection (default: {QDRANT_COLLECTION})")
    args = ap.parse_args()

    question = args.question
    ollama = OllamaClient(host=OLLAMA_HOST)
    if QDRANT_MODE == "local":
        index = QdrantIndex(url=None, path=QDRANT_PATH, collection=args.collection, api_key=None)
    else:
        tls_verify = QDRANT_CA_CERT.strip() or QDRANT_TLS_VERIFY
        index = QdrantIndex(
            url=QDRANT_URL,
            path=None,
            collection=args.collection,
            api_key=(QDRANT_API_KEY or None),
            tls_verify=tls_verify,
            check_compatibility=QDRANT_CHECK_COMPATIBILITY,
        )

    qvec = ollama.embed_one(OLLAMA_EMBED_MODEL, question)
    results = index.search(query_vector=qvec, limit=max(1, args.k))

    print("[bold]Top results:[/bold]")
    for r in results:
        payload = r.payload or {}
        print(f"- score={r.score:.4f} {label_from_payload(payload)}")

    context = build_context(results)
    if args.show_context:
        print("\n[bold]Context (retrieved):[/bold]")
        print(context if context else "(empty)")

    prompt = (
        "Bạn là trợ lý tìm kiếm sản phẩm.\n"
        "Dựa trên NGỮ CẢNH (các dòng dữ liệu sản phẩm) hãy trả lời.\n"
        "- Nếu câu hỏi là 'tìm sản phẩm', hãy liệt kê tối đa 5 kết quả phù hợp.\n"
        "- Với mỗi kết quả, cố gắng trích các trường hữu ích nếu có trong ngữ cảnh như: "
        "Supplier_SKU_Id, ShortName, MarketingName, Brand, Model, TechnicalDetails.\n"
        "- Nếu không đủ thông tin, nói rõ là thiếu.\n\n"
        f"NGỮ CẢNH:\n{context}\n\n"
        f"CÂU HỎI: {question}"
    )

    answer = ollama.chat(
        model=OLLAMA_LLM_MODEL,
        messages=[
            {"role": "system", "content": "Trả lời tiếng Việt, ngắn gọn, có trích xuất trường dữ liệu khi phù hợp."},
            {"role": "user", "content": prompt},
        ],
        options={"temperature": 0.2},
    )

    print("\n[bold]Answer:[/bold]")
    print(answer)


if __name__ == "__main__":
    main()


