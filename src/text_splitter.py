from __future__ import annotations

from typing import Iterable


def chunk_text(text: str, *, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    """
    Simple character-based chunking with overlap.

    - max_chars: maximum length of each chunk
    - overlap: number of chars overlapped between consecutive chunks
    """
    text = (text or "").strip()
    if not text:
        return []
    if max_chars <= 0:
        return [text]
    if overlap < 0:
        overlap = 0
    if overlap >= max_chars:
        overlap = max(0, max_chars // 4)

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        chunks.append(text[start:end])
        if end == n:
            break
        start = max(0, end - overlap)
    return chunks


def non_empty(items: Iterable[str]) -> list[str]:
    return [x for x in (i.strip() for i in items) if x]


