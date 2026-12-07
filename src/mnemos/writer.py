"""Read a settled episode and store self-contained memories."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from uuid import uuid4
from zoneinfo import ZoneInfo

import httpx

from mnemos.extract import Candidate, extract_local
from mnemos.records import Memory
from mnemos.search import hybrid_search
from mnemos.sparse import sparse_vector
from mnemos.validate import rejection

_SYSTEM = """You write memories for a long-term store. Return a JSON array only.
Each item has text, tier (fact|event|note|habit|directive), subject, entities, importance (1-5),
category, expires_at (ISO or null), pattern (or null), occurred_at (ISO or null).
Rules:
1. Self-contained: the subject is in the sentence.
2. Separate a lasting fact from a dated event.
3. Absolute dates only, taken from that turn's timestamp. Never write today, tomorrow, or a weekday name.
4. Final state only, after corrections.
5. Facts come from the user's words. Assistant turns are context only.
6. Do not repeat a memory that is already known.
Negations are not memories; skip them.
"""


def write_episode(runtime, job) -> tuple[list[str], str]:
    turns = [runtime.buffer.get_turn(turn_id) for turn_id in job.turn_ids]
    turns = [turn for turn in turns if turn is not None]
    if not turns:
        return [], ""
    bank = runtime.settings.bank(job.bank)
    zone = ZoneInfo(bank.timezone)
    user_turns = [(_parse(turn.at), turn.user_text) for turn in turns]
    summary = "\n".join(text for _at, text in user_turns)
    now = _parse(turns[-1].at)
    known = _known(runtime, job.bank, summary, now)
    candidates = None
    if runtime.settings.writer.url:
        candidates = _from_model(runtime, job, turns, known, bank.user_name)
    if candidates is None:
        if not runtime.settings.writer.local_fallback:
            raise RuntimeError("writer model is unavailable")
        candidates = extract_local(
            user_turns,
            user_name=bank.user_name,
            timezone_name=bank.timezone,
            day_ends_at_hour=bank.day_ends_at_hour,
            known_texts=[memory.text for memory in known],
        )
    ids: list[str] = []
    for candidate in candidates:
        if rejection(candidate.text, tier=candidate.tier, expires_at=candidate.expires_at, now=now):
            continue
        memory = _memory(job, candidate, learned_at=now, agent=turns[-1].agent, turn_ids=job.turn_ids)
        dense = runtime.embedder.embed_one(memory.text)
        indices, values = sparse_vector(memory.text)
        with runtime.lock:
            runtime.store.upsert_memory(memory, dense, indices, values)
        if memory.pattern:
            runtime.buffer.add_sample(
                bank=job.bank,
                pattern=memory.pattern,
                day=now.astimezone(zone).date().isoformat(),
                text=memory.text,
                note_id=memory.id,
            )
        ids.append(memory.id)
    return ids, summary


def _known(runtime, bank: str, summary: str, now: datetime):
    try:
        return hybrid_search(
            runtime.store,
            runtime.embedder,
            bank=bank,
            query=summary,
            now=now,
            dense_k=12,
            sparse_k=12,
        )[:12]
    except Exception:
        return []


def _memory(job, candidate: Candidate, *, learned_at: datetime, agent: str, turn_ids: list[int]) -> Memory:
    return Memory(
        id=str(uuid4()),
        bank=job.bank,
        text=candidate.text,
        tier=candidate.tier,  # type: ignore[arg-type]
        category=candidate.category,
        subject=candidate.subject,
        entities=candidate.entities,
        importance=candidate.importance,
        learned_at=learned_at,
        occurred_at=candidate.occurred_at,
        expires_at=candidate.expires_at,
        pattern=candidate.pattern,
        source={
            "agent": agent,
            "episode_id": job.episode_id,
            "turn_ids": turn_ids,
        },
    )


def _from_model(runtime, job, turns, known, user_name: str) -> list[Candidate] | None:
    config = runtime.settings.writer
    lines = [f"User name: {user_name}"]
    if job.context_ids:
        lines.append("Context only, do not extract:")
        for turn_id in job.context_ids:
            turn = runtime.buffer.get_turn(turn_id)
            if turn:
                lines.append(f"- [{turn.at}] user: {turn.user_text}")
    lines.append("Episode:")
    for turn in turns:
        lines.append(f"- [{turn.at}] user: {turn.user_text}")
        if turn.assistant_text:
            lines.append(f"  assistant (context only): {turn.assistant_text}")
    if known:
        lines.append("Already known:")
        for memory in known:
            lines.append(f"- {memory.text}")
    prompt = "\n".join(lines)
    for model in (config.model, config.fallback):
        parsed = _complete(config, model, prompt)
        if parsed is not None:
            return parsed
    return None


def _complete(config, model: str, prompt: str) -> list[Candidate] | None:
    key = os.environ.get(config.key_env, "")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    body = {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": prompt},
        ],
    }
    if config.extra_body:
        body["extra_body"] = config.extra_body
    try:
        response = httpx.post(
            config.url.rstrip("/") + "/chat/completions",
            headers=headers,
            json=body,
            timeout=config.timeout_s,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        return [_candidate(item) for item in _json_array(content)]
    except Exception:
        return None


def _json_array(content: str) -> list[dict]:
    match = re.search(r"\[.*\]", content, re.DOTALL)
    if not match:
        raise ValueError("writer did not return a JSON array")
    data = json.loads(match.group(0))
    if not isinstance(data, list):
        raise ValueError("writer JSON was not a list")
    return data


def _candidate(item: dict) -> Candidate:
    def when(value):
        if not value:
            return None
        parsed = datetime.fromisoformat(value)
        return parsed

    return Candidate(
        text=str(item.get("text") or "").strip(),
        tier=str(item.get("tier") or "fact"),
        subject=str(item.get("subject") or ""),
        entities=list(item.get("entities") or []),
        importance=int(item.get("importance") or 3),
        category=str(item.get("category") or "general"),
        expires_at=when(item.get("expires_at")),
        pattern=item.get("pattern"),
        occurred_at=when(item.get("occurred_at")),
    )


def _parse(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        from datetime import timezone

        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed
