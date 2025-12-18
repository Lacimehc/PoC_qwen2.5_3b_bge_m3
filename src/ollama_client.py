from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import requests


class OllamaError(RuntimeError):
    pass


@dataclass(frozen=True)
class OllamaClient:
    host: str = "http://localhost:11434"
    timeout_s: int = 120

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = self.host.rstrip("/") + path
        try:
            r = requests.post(url, json=payload, timeout=self.timeout_s)
        except requests.RequestException as e:
            raise OllamaError(f"Failed to call Ollama at {url}: {e}") from e
        if not r.ok:
            raise OllamaError(f"Ollama HTTP {r.status_code} at {url}: {r.text}")
        try:
            return r.json()
        except ValueError as e:
            raise OllamaError(f"Invalid JSON from Ollama at {url}: {r.text[:500]}") from e

    def embed_one(self, model: str, text: str) -> list[float]:
        """
        Returns a single embedding vector.

        Tries both endpoints for compatibility:
        - /api/embeddings (older): {model, prompt} -> {embedding: [...]}
        - /api/embed (newer): {model, input: [..] or string} -> {embeddings: [[...]]}
        """
        # 1) older endpoint
        try:
            out = self._post("/api/embeddings", {"model": model, "prompt": text})
            emb = out.get("embedding")
            if isinstance(emb, list) and emb and isinstance(emb[0], (float, int)):
                return [float(x) for x in emb]
        except OllamaError:
            pass

        # 2) newer endpoint
        out = self._post("/api/embed", {"model": model, "input": [text]})
        embs = out.get("embeddings")
        if (
            isinstance(embs, list)
            and len(embs) == 1
            and isinstance(embs[0], list)
            and embs[0]
        ):
            return [float(x) for x in embs[0]]
        raise OllamaError(f"Unexpected embed response: keys={list(out.keys())}")

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        stream: bool = False,
        options: dict[str, Any] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": stream,
        }
        if options:
            payload["options"] = options

        out = self._post("/api/chat", payload)
        msg = out.get("message") or {}
        content = msg.get("content")
        if not isinstance(content, str):
            raise OllamaError(f"Unexpected chat response: {out}")
        return content

    def embed_many(self, model: str, texts: Iterable[str]) -> list[list[float]]:
        texts_list = list(texts)
        if not texts_list:
            return []

        # Prefer batch embedding when available
        try:
            out = self._post("/api/embed", {"model": model, "input": texts_list})
            embs = out.get("embeddings")
            if (
                isinstance(embs, list)
                and len(embs) == len(texts_list)
                and all(isinstance(v, list) for v in embs)
            ):
                return [[float(x) for x in v] for v in embs]
        except OllamaError:
            pass

        # Fallback to per-item embedding
        return [self.embed_one(model, t) for t in texts_list]


