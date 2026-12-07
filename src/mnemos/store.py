"""Qdrant collections for memories and episodes.

Named vectors: dense (embedding of text) and sparse (BM25). Payload indexes are
created for a server deployment. The local file client still applies filters.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    DatetimeRange,
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from mnemos.records import Memory, memory_from_payload

MEMORIES = "memories"
EPISODES = "episodes"

_INDEXES = {
    "bank": PayloadSchemaType.KEYWORD,
    "tier": PayloadSchemaType.KEYWORD,
    "status": PayloadSchemaType.KEYWORD,
    "category": PayloadSchemaType.KEYWORD,
    "subject": PayloadSchemaType.KEYWORD,
    "entities": PayloadSchemaType.KEYWORD,
    "learned_at": PayloadSchemaType.DATETIME,
    "expires_at": PayloadSchemaType.DATETIME,
    "pattern": PayloadSchemaType.KEYWORD,
}


class Store:
    def __init__(self, *, path: str | None = None, url: str | None = None, api_key: str | None = None):
        if url:
            self.client = QdrantClient(url=url, api_key=api_key)
            self.mode = "server"
        else:
            self.client = QdrantClient(path=path or ":memory:")
            self.mode = "local"
        self.dense_size: int | None = None

    def close(self) -> None:
        self.client.close()

    def ensure(self, dense_size: int) -> None:
        self.dense_size = dense_size
        self._ensure_memories(dense_size)
        self._ensure_episodes(dense_size)

    def _ensure_memories(self, dense_size: int) -> None:
        if self.client.collection_exists(MEMORIES):
            current = self._dense_size(MEMORIES)
            if current != dense_size:
                raise RuntimeError(
                    f"memories collection is {current}-d and the embedder is {dense_size}-d. "
                    "Run a re-embed before changing the embedding model."
                )
            return
        self.client.create_collection(
            MEMORIES,
            vectors_config={"dense": VectorParams(size=dense_size, distance=Distance.COSINE)},
            sparse_vectors_config={"sparse": SparseVectorParams()},
        )
        for field, schema in _INDEXES.items():
            self.client.create_payload_index(MEMORIES, field, schema)

    def _ensure_episodes(self, dense_size: int) -> None:
        if self.client.collection_exists(EPISODES):
            return
        self.client.create_collection(
            EPISODES,
            vectors_config={"dense": VectorParams(size=dense_size, distance=Distance.COSINE)},
        )
        self.client.create_payload_index(EPISODES, "bank", PayloadSchemaType.KEYWORD)

    def _dense_size(self, collection: str) -> int:
        info = self.client.get_collection(collection)
        vectors = info.config.params.vectors
        dense = vectors["dense"] if isinstance(vectors, dict) else vectors
        return int(dense.size)

    def upsert_memory(
        self,
        memory: Memory,
        dense: list[float],
        sparse_indices: list[int],
        sparse_values: list[float],
    ) -> None:
        if not sparse_indices:
            sparse_indices, sparse_values = [0], [1e-9]
        self.client.upsert(
            MEMORIES,
            points=[
                PointStruct(
                    id=memory.id,
                    vector={
                        "dense": dense,
                        "sparse": SparseVector(indices=sparse_indices, values=sparse_values),
                    },
                    payload=memory.payload(),
                )
            ],
        )

    def get_memory(self, memory_id: str) -> Memory | None:
        points = self.client.retrieve(MEMORIES, ids=[memory_id], with_payload=True)
        if not points:
            return None
        return memory_from_payload(points[0].payload)

    def delete_memory(self, memory_id: str) -> None:
        self.client.delete(MEMORIES, points_selector=[memory_id])

    def patch_memory(self, memory_id: str, fields: dict[str, Any]) -> Memory | None:
        current = self.get_memory(memory_id)
        if current is None:
            return None
        updated = current.model_copy(update=fields)
        self.client.set_payload(MEMORIES, payload=updated.payload(), points=[memory_id])
        return updated

    def search_dense(
        self,
        vector: list[float],
        query_filter: Filter,
        limit: int,
    ) -> list[tuple[Memory, float]]:
        result = self.client.query_points(
            MEMORIES,
            query=vector,
            using="dense",
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        return _scored(result.points)

    def search_sparse(
        self,
        indices: list[int],
        values: list[float],
        query_filter: Filter,
        limit: int,
    ) -> list[tuple[Memory, float]]:
        if not indices:
            return []
        result = self.client.query_points(
            MEMORIES,
            query=SparseVector(indices=indices, values=values),
            using="sparse",
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        return _scored(result.points)

    def scroll(self, query_filter: Filter, limit: int = 256) -> list[Memory]:
        points, _ = self.client.scroll(
            MEMORIES,
            scroll_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        return [memory_from_payload(point.payload) for point in points]

    def count(self) -> int:
        if not self.client.collection_exists(MEMORIES):
            return 0
        return int(self.client.count(MEMORIES, exact=True).count)

    def upsert_episode(
        self,
        episode_id: str,
        dense: list[float],
        payload: dict,
    ) -> None:
        self.client.upsert(
            EPISODES,
            points=[PointStruct(id=episode_id, vector={"dense": dense}, payload=payload)],
        )

    def scroll_episodes(self, bank: str, limit: int = 100) -> list[dict]:
        if not self.client.collection_exists(EPISODES):
            return []
        points, _ = self.client.scroll(
            EPISODES,
            scroll_filter=Filter(must=[FieldCondition(key="bank", match=MatchValue(value=bank))]),
            limit=limit,
            with_payload=True,
        )
        return [dict(point.payload) for point in points]

    def get_episode(self, episode_id: str) -> dict | None:
        points = self.client.retrieve(EPISODES, ids=[episode_id], with_payload=True)
        if not points:
            return None
        return dict(points[0].payload)


def active_filter(bank: str, now: datetime, *, tiers: list[str] | None = None) -> Filter:
    """Active memories in a bank. Notes only while expires_at is still ahead."""
    must: list = [
        FieldCondition(key="bank", match=MatchValue(value=bank)),
        FieldCondition(key="status", match=MatchValue(value="active")),
    ]
    if tiers:
        must.append(FieldCondition(key="tier", match=MatchAny(any=tiers)))
        if tiers == ["note"] or set(tiers) == {"note"}:
            must.append(
                FieldCondition(key="expires_at", range=DatetimeRange(gt=now.isoformat()))
            )
        return Filter(must=must)
    return Filter(
        must=must,
        should=[
            FieldCondition(
                key="tier",
                match=MatchAny(any=["fact", "event", "habit", "directive"]),
            ),
            Filter(
                must=[
                    FieldCondition(key="tier", match=MatchValue(value="note")),
                    FieldCondition(key="expires_at", range=DatetimeRange(gt=now.isoformat())),
                ]
            ),
        ],
    )


def list_filter(
    bank: str,
    *,
    tier: str | None = None,
    status: str | None = None,
    category: str | None = None,
    subject: str | None = None,
) -> Filter:
    must = [FieldCondition(key="bank", match=MatchValue(value=bank))]
    if tier:
        must.append(FieldCondition(key="tier", match=MatchValue(value=tier)))
    if status:
        must.append(FieldCondition(key="status", match=MatchValue(value=status)))
    if category:
        must.append(FieldCondition(key="category", match=MatchValue(value=category)))
    if subject:
        must.append(FieldCondition(key="subject", match=MatchValue(value=subject)))
    return Filter(must=must)


def _scored(points) -> list[tuple[Memory, float]]:
    return [(memory_from_payload(point.payload), float(point.score or 0.0)) for point in points]
