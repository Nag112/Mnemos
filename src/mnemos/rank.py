"""Final score, threshold, subject dedupe, and the token budget."""

from __future__ import annotations

import math
from datetime import datetime, timezone

from mnemos.records import Memory

DECAY_TIERS = {"event", "note"}


def _aware(value: datetime, now: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=now.tzinfo or timezone.utc)
    return value


def recency(memory: Memory, now: datetime, event_half_life_days: float, note_half_life_days: float) -> float:
    if memory.tier not in DECAY_TIERS:
        return 0.0
    anchor = _aware(memory.occurred_at or memory.learned_at, now)
    current = _aware(now, now)
    age_days = max(0.0, (current - anchor).total_seconds() / 86400)
    half_life = event_half_life_days if memory.tier == "event" else note_half_life_days
    if half_life <= 0:
        return 0.0
    return 0.5 ** (age_days / half_life)


def final_score(
    memory: Memory,
    rerank_score: float,
    now: datetime,
    *,
    event_half_life_days: float,
    note_half_life_days: float,
) -> float:
    importance = max(1, min(5, memory.importance)) / 5
    return (
        rerank_score
        + 0.15 * importance
        + recency(memory, now, event_half_life_days, note_half_life_days)
        + 0.05 * math.log1p(memory.recall_count)
    )


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def select_memories(
    scored: list[tuple[Memory, float, float]],
    *,
    now: datetime,
    threshold: float,
    max_items: int,
    max_tokens: int,
) -> list[tuple[Memory, float]]:
    """scored rows are (memory, rerank_score, final_score)."""
    passed = [row for row in scored if row[1] >= threshold and row[0].tier != "directive"]
    by_subject: dict[str, tuple[Memory, float, float]] = {}
    rest: list[tuple[Memory, float, float]] = []
    for row in passed:
        subject = row[0].subject.strip().lower()
        if not subject:
            rest.append(row)
            continue
        current = by_subject.get(subject)
        if current is None or _aware(row[0].learned_at, now) >= _aware(current[0].learned_at, now):
            by_subject[subject] = row
    chosen = rest + list(by_subject.values())
    chosen.sort(key=lambda row: row[2], reverse=True)
    kept: list[tuple[Memory, float]] = []
    used = 0
    for memory, _rerank, score in chosen:
        if len(kept) >= max_items:
            break
        cost = estimate_tokens(memory.text)
        if kept and used + cost > max_tokens:
            continue
        if not kept and cost > max_tokens:
            kept.append((memory, score))
            break
        kept.append((memory, score))
        used += cost
    return kept
