"""Hybrid search: dense top-k, sparse top-k, fused with reciprocal rank fusion."""

from __future__ import annotations

from datetime import datetime

from mnemos.embed import Embedder
from mnemos.records import Memory
from mnemos.sparse import sparse_vector
from mnemos.store import Store, active_filter, list_filter

RRF_K = 60


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, memory_id in enumerate(ranking, start=1):
            scores[memory_id] = scores.get(memory_id, 0.0) + 1.0 / (k + rank)
    return scores


def _still_visible(memory: Memory, now: datetime) -> bool:
    if memory.status != "active":
        return False
    if memory.tier != "note":
        return True
    if memory.expires_at is None:
        return False
    expires = memory.expires_at
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=now.tzinfo)
    return expires > now


def hybrid_search(
    store: Store,
    embedder: Embedder,
    *,
    bank: str,
    query: str,
    now: datetime,
    dense_k: int = 40,
    sparse_k: int = 40,
    tiers: list[str] | None = None,
    include_superseded: bool = False,
) -> list[Memory]:
    query_filter = active_filter(bank, now, tiers=tiers)
    if include_superseded:
        query_filter = list_filter(bank, tier=tiers[0] if tiers and len(tiers) == 1 else None)
    dense_hits = store.search_dense(embedder.embed_one(query), query_filter, dense_k)
    indices, values = sparse_vector(query)
    sparse_hits = store.search_sparse(indices, values, query_filter, sparse_k)
    by_id: dict[str, Memory] = {}
    for memory, _score in dense_hits + sparse_hits:
        if _still_visible(memory, now) or include_superseded:
            by_id[memory.id] = memory
    fused = reciprocal_rank_fusion(
        [
            [memory.id for memory, _score in dense_hits if memory.id in by_id],
            [memory.id for memory, _score in sparse_hits if memory.id in by_id],
        ]
    )
    return [by_id[memory_id] for memory_id in sorted(fused, key=fused.get, reverse=True)]


def active_directives(store: Store, bank: str) -> list[Memory]:
    return store.scroll(list_filter(bank, tier="directive", status="active"), limit=64)
