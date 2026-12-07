"""Decide whether a candidate adds, repeats, merges, supersedes, or invalidates."""

from __future__ import annotations

import re
from datetime import datetime
from uuid import uuid4

from mnemos.extract import Candidate
from mnemos.records import Memory
from mnemos.search import hybrid_search
from mnemos.sparse import sparse_vector
from mnemos.store import list_filter
from mnemos.text import STOPWORDS, tokenize

_PURE_NEGATION = re.compile(
    r"\b(no longer true|is not true|isn't true|no longer the case)\b",
    re.IGNORECASE,
)
_NEGATION = re.compile(r"\b(not|no|never|isn't|aren't|doesn't|don't)\b", re.IGNORECASE)


def keep(runtime, job, candidate: Candidate, now: datetime) -> str | None:
    from mnemos.metrics import MEMORY_ACTIONS

    neighbours = _neighbours(runtime, job.bank, candidate, now)
    target, score = _closest(runtime, candidate, neighbours)
    action = _action(candidate, target, score, runtime.settings.consolidate)
    MEMORY_ACTIONS.labels(action).inc()
    if action == "add":
        return _insert(runtime, job, candidate, now, supersedes=[])
    if action == "drop" or target is None:
        return None
    if action == "skip":
        runtime.store.patch_memory(target.id, {"last_confirmed_at": now})
        return None
    if action == "invalidate":
        runtime.store.patch_memory(target.id, {"status": "invalidated"})
        return None
    text = candidate.text
    if action == "merge" and target.text not in candidate.text:
        text = f"{target.text.rstrip('.')} . {candidate.text}"
    new_id = _insert(
        runtime,
        job,
        Candidate(**{**candidate.__dict__, "text": text}),
        now,
        supersedes=[target.id],
    )
    runtime.store.patch_memory(
        target.id,
        {"status": "superseded", "superseded_by": [*target.superseded_by, new_id]},
    )
    return new_id


def _action(candidate: Candidate, target: Memory | None, score: float, settings) -> str:
    if _PURE_NEGATION.search(candidate.text):
        return "invalidate" if target is not None else "drop"
    if target is None:
        return "add"
    if _contradicts(candidate.text, target.text):
        return "supersede"
    if _normalize(candidate.text) == _normalize(target.text) or score >= settings.duplicate_cosine:
        return "skip"
    same_subject = candidate.subject and target.subject.lower() == candidate.subject.lower()
    if score >= settings.similar_cosine or same_subject:
        return "merge"
    return "add"


def _contradicts(left: str, right: str) -> bool:
    if bool(_NEGATION.search(left)) == bool(_NEGATION.search(right)):
        return False
    left_tokens = _content(left)
    right_tokens = _content(right)
    if not left_tokens or not right_tokens:
        return False
    overlap = len(left_tokens & right_tokens) / min(len(left_tokens), len(right_tokens))
    return overlap >= 0.5


def _content(text: str) -> set[str]:
    return {token for token in tokenize(text) if token not in STOPWORDS and token not in {"not", "no", "never"}}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip(" .")


def _closest(runtime, candidate: Candidate, neighbours: list[Memory]) -> tuple[Memory | None, float]:
    if not neighbours:
        return None, 0.0
    probe = runtime.embedder.embed_one(candidate.text)
    best: Memory | None = None
    best_score = -1.0
    for memory in neighbours:
        score = _cosine(probe, runtime.embedder.embed_one(memory.text))
        if score > best_score:
            best = memory
            best_score = score
    return best, best_score


def _cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=False))


def _neighbours(runtime, bank: str, candidate: Candidate, now: datetime) -> list[Memory]:
    found: dict[str, Memory] = {}
    try:
        for memory in hybrid_search(
            runtime.store,
            runtime.embedder,
            bank=bank,
            query=candidate.text,
            now=now,
            dense_k=runtime.settings.consolidate.neighbours,
            sparse_k=runtime.settings.consolidate.neighbours,
        ):
            found[memory.id] = memory
    except Exception:
        pass
    if candidate.subject:
        for memory in runtime.store.scroll(
            list_filter(bank, subject=candidate.subject, status="active"),
            limit=32,
        ):
            found[memory.id] = memory
    probe = runtime.embedder.embed_one(candidate.text)
    threshold = runtime.settings.consolidate.similar_cosine
    kept = []
    for memory in found.values():
        if memory.status != "active":
            continue
        same_subject = candidate.subject and memory.subject.lower() == candidate.subject.lower()
        if same_subject or _cosine(probe, runtime.embedder.embed_one(memory.text)) >= threshold:
            kept.append(memory)
    return kept


def _insert(runtime, job, candidate: Candidate, now: datetime, supersedes: list[str]) -> str:
    agent = "mnemos"
    turn = runtime.buffer.get_turn(job.turn_ids[-1]) if job.turn_ids else None
    if turn is not None:
        agent = turn.agent
    memory = Memory(
        id=str(uuid4()),
        bank=job.bank,
        text=candidate.text,
        tier=candidate.tier,  # type: ignore[arg-type]
        category=candidate.category,
        subject=candidate.subject,
        entities=candidate.entities,
        importance=candidate.importance,
        learned_at=now,
        occurred_at=candidate.occurred_at,
        expires_at=candidate.expires_at,
        pattern=candidate.pattern,
        supersedes=supersedes,
        source={"agent": agent, "episode_id": job.episode_id, "turn_ids": list(job.turn_ids)},
    )
    dense = runtime.embedder.embed_one(memory.text)
    indices, values = sparse_vector(memory.text)
    runtime.store.upsert_memory(memory, dense, indices, values)
    if memory.pattern:
        from zoneinfo import ZoneInfo

        zone = ZoneInfo(runtime.settings.bank(job.bank).timezone)
        runtime.buffer.add_sample(
            bank=job.bank,
            pattern=memory.pattern,
            day=now.astimezone(zone).date().isoformat(),
            text=memory.text,
            note_id=memory.id,
        )
    return memory.id
