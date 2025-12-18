from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm


@dataclass(frozen=True)
class QdrantIndex:
    url: str | None
    path: str | None
    collection: str
    api_key: str | None = None
    tls_verify: bool | str | None = True
    check_compatibility: bool = True

    def client(self) -> QdrantClient:
        if self.url:
            # Qdrant Cloud typically requires api_key
            # `tls_verify` can be:
            # - True/False
            # - path to a CA bundle file (str)
            kwargs: dict[str, Any] = {}
            if self.tls_verify is not None:
                kwargs["verify"] = self.tls_verify
            return QdrantClient(
                url=self.url,
                api_key=self.api_key,
                prefer_grpc=False,
                check_compatibility=self.check_compatibility,
                **kwargs,
            )
        if self.path:
            return QdrantClient(path=self.path)
        raise ValueError("Either url or path must be set for QdrantIndex")

    def recreate_collection(self, vector_size: int, distance: qm.Distance = qm.Distance.COSINE) -> None:
        c = self.client()
        if c.collection_exists(self.collection):
            c.delete_collection(self.collection)
        c.create_collection(
            collection_name=self.collection,
            vectors_config=qm.VectorParams(size=vector_size, distance=distance),
        )

    def ensure_collection(self, vector_size: int, distance: qm.Distance = qm.Distance.COSINE) -> None:
        c = self.client()
        if c.collection_exists(self.collection):
            return
        c.create_collection(
            collection_name=self.collection,
            vectors_config=qm.VectorParams(size=vector_size, distance=distance),
        )

    def upsert_texts(
        self,
        ids: list[int | str],
        embeddings: list[list[float]],
        payloads: list[dict[str, Any]],
    ) -> None:
        if not (len(ids) == len(embeddings) == len(payloads)):
            raise ValueError("ids/embeddings/payloads must have the same length")
        c = self.client()
        c.upsert(
            collection_name=self.collection,
            points=[
                qm.PointStruct(id=ids[i], vector=embeddings[i], payload=payloads[i])
                for i in range(len(ids))
            ],
        )

    def search(self, query_vector: list[float], limit: int = 5) -> list[qm.ScoredPoint]:
        c = self.client()
        # qdrant-client < 1.16 had `search()`, 1.16+ uses `query_points()`.
        if hasattr(c, "search"):
            return c.search(
                collection_name=self.collection,
                query_vector=query_vector,
                limit=limit,
                with_payload=True,
            )
        resp = c.query_points(
            collection_name=self.collection,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )
        return list(resp.points or [])


