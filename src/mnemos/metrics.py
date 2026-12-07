"""Prometheus metrics. Scrape /metrics; nothing here calls the network."""

from __future__ import annotations

from datetime import datetime, timezone

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

RECALL_LATENCY = Histogram(
    "mnemos_recall_latency_seconds",
    "Recall latency by stage",
    ["stage"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5),
)
RECALL_CANDIDATES = Histogram(
    "mnemos_recall_candidates",
    "Hybrid candidates before rerank",
    buckets=(0, 1, 5, 10, 20, 40, 80),
)
RECALL_ITEMS = Histogram(
    "mnemos_recall_items",
    "Memories injected into a turn",
    buckets=(0, 1, 2, 4, 8, 12),
)
WRITER_CALLS = Counter("mnemos_writer_calls_total", "Episode writer attempts", ["result"])
MEMORY_ACTIONS = Counter("mnemos_memory_actions_total", "Consolidation actions", ["action"])
OPEN_TURNS = Gauge("mnemos_open_turns", "Turns waiting in the episode buffer")
OLDEST_OPEN = Gauge("mnemos_oldest_open_seconds", "Age of the oldest open turn")
QDRANT_POINTS = Gauge("mnemos_qdrant_points", "Points in the memories collection")

CONTENT_TYPE = CONTENT_TYPE_LATEST


def render(runtime) -> bytes:
    OPEN_TURNS.set(runtime.buffer.open_count())
    oldest = runtime.buffer.oldest_open_at()
    if oldest:
        then = datetime.fromisoformat(oldest)
        if then.tzinfo is None:
            then = then.replace(tzinfo=timezone.utc)
        OLDEST_OPEN.set(max(0.0, (datetime.now(timezone.utc) - then).total_seconds()))
    else:
        OLDEST_OPEN.set(0)
    try:
        QDRANT_POINTS.set(runtime.store.count())
    except Exception:
        QDRANT_POINTS.set(0)
    return generate_latest()
