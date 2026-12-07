"""Fast path: search wide, rerank narrow, format a block the agent injects unchanged."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone

from mnemos.config import Settings
from mnemos.metrics import RECALL_CANDIDATES, RECALL_ITEMS, RECALL_LATENCY
from mnemos.embed import Embedder
from mnemos.format import render_block
from mnemos.rank import final_score, select_memories
from mnemos.records import Memory
from mnemos.rerank import Reranker
from mnemos.search import active_directives, hybrid_search
from mnemos.store import Store


@dataclass
class ScoredMemory:
    memory: Memory
    score: float


@dataclass
class Recall:
    block: str
    memories: list[ScoredMemory]
    latency_ms: int
    candidates: int


def build_query(query: str, recent: list[str] | None) -> str:
    parts = [query.strip()]
    for turn in (recent or [])[-2:]:
        if turn and turn.strip():
            parts.append(turn.strip())
    return "\n".join(parts)


def run_recall(
    *,
    settings: Settings,
    store: Store,
    embedder: Embedder,
    reranker: Reranker,
    bank: str,
    query: str,
    recent: list[str] | None,
    now: datetime,
    max_tokens: int | None = None,
    tiers: list[str] | None = None,
    limit: int | None = None,
    include_superseded: bool = False,
    inject: bool = True,
) -> Recall:
    started = time.perf_counter()
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    text = build_query(query, recent)
    search_started = time.perf_counter()
    candidates = hybrid_search(
        store,
        embedder,
        bank=bank,
        query=text,
        now=now,
        dense_k=settings.recall.dense_k,
        sparse_k=settings.recall.sparse_k,
        tiers=tiers,
        include_superseded=include_superseded,
    )
    directives = [] if tiers else active_directives(store, bank)
    directive_ids = {memory.id for memory in directives}
    ranked_pool = [memory for memory in candidates if memory.id not in directive_ids]
    RECALL_LATENCY.labels("search").observe(time.perf_counter() - search_started)
    RECALL_CANDIDATES.observe(len(candidates))
    rerank_started = time.perf_counter()
    reranked = reranker.score(text, ranked_pool)
    RECALL_LATENCY.labels("rerank").observe(time.perf_counter() - rerank_started)
    scored = [
        (
            memory,
            rerank_score,
            final_score(
                memory,
                rerank_score,
                now,
                event_half_life_days=settings.recall.event_half_life_days,
                note_half_life_days=settings.recall.note_half_life_days,
            ),
        )
        for memory, rerank_score in reranked
    ]
    budget = max_tokens if max_tokens is not None else settings.recall.max_tokens
    cap = limit if limit is not None else settings.recall.max_items
    selected = select_memories(
        scored,
        now=now,
        threshold=settings.recall.rerank_threshold,
        max_items=cap,
        max_tokens=budget,
    )
    today = [memory for memory, _score in selected if memory.tier == "note"]
    long_term = [memory for memory, _score in selected if memory.tier != "note"]
    bank_tz = settings.bank(bank).timezone
    block = ""
    if inject:
        block = render_block(
            now=now,
            timezone_name=bank_tz,
            directives=directives,
            today=today,
            long_term=long_term,
        )
    memories = [ScoredMemory(memory, score) for memory, score in selected]
    if inject:
        memories = [ScoredMemory(memory, 1.0) for memory in directives] + memories
    elapsed = int((time.perf_counter() - started) * 1000)
    RECALL_LATENCY.labels("total").observe(elapsed / 1000)
    RECALL_ITEMS.observe(len(memories))
    return Recall(block=block, memories=memories, latency_ms=elapsed, candidates=len(candidates))
