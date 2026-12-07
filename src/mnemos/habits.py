"""Five distinct days of the same pattern become one habit sentence."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from uuid import uuid4
from mnemos.records import Memory
from mnemos.sparse import sparse_vector
from mnemos.store import list_filter

_TIME = re.compile(r"\b(\d{1,2}):(\d{2})\s*(AM|PM)?\b", re.IGNORECASE)


def learn_habits(runtime, now: datetime) -> list[str]:
    written: list[str] = []
    for bank, pattern in runtime.buffer.pattern_keys():
        days = runtime.buffer.distinct_sample_days(bank, pattern)
        if len(days) < runtime.settings.habits.min_days:
            continue
        existing = _existing(runtime, bank, pattern)
        if existing is not None:
            learned = existing.learned_at
            if learned.tzinfo is None:
                learned = learned.replace(tzinfo=now.tzinfo)
            if now - learned < timedelta(days=runtime.settings.habits.refresh_days):
                continue
        samples = runtime.buffer.samples(bank, pattern)
        text = _sentence(runtime.settings.bank(bank).user_name, pattern, samples)
        memory = Memory(
            id=str(uuid4()),
            bank=bank,
            text=text,
            tier="habit",
            category="habit",
            subject=pattern.replace("_", " "),
            importance=3,
            learned_at=now,
            pattern=pattern,
            supersedes=[existing.id] if existing else [],
            source={"agent": "mnemos", "pattern": pattern, "days": days},
        )
        runtime.store.upsert_memory(
            memory,
            runtime.embedder.embed_one(text),
            *sparse_vector(text),
        )
        if existing is not None:
            runtime.store.patch_memory(
                existing.id,
                {"status": "superseded", "superseded_by": [*existing.superseded_by, memory.id]},
            )
        written.append(memory.id)
    return written


def _existing(runtime, bank: str, pattern: str) -> Memory | None:
    rows = runtime.store.scroll(list_filter(bank, tier="habit", status="active"), limit=50)
    for memory in rows:
        if memory.pattern == pattern:
            return memory
    return None


def _sentence(user_name: str, pattern: str, samples) -> str:
    if pattern == "office_swipe_in_time":
        minutes = [minute for sample in samples for minute in _minutes(sample.text)]
        if minutes:
            start = _clock(min(minutes))
            end = _clock(max(minutes))
            weekdays = all(_is_weekday(sample.day) for sample in samples)
            when = "on weekdays" if weekdays else "across the sampled days"
            return f"{user_name} usually swipes in between {start} and {end} {when}."
    return f"{user_name} has a repeating pattern: {pattern.replace('_', ' ')}."


def _minutes(text: str) -> list[int]:
    found = []
    for hour, minute, suffix in _TIME.findall(text):
        value = int(hour)
        if suffix:
            suffix = suffix.upper()
            if suffix == "PM" and value != 12:
                value += 12
            if suffix == "AM" and value == 12:
                value = 0
        found.append(value * 60 + int(minute))
    return found


def _clock(minutes: int) -> str:
    hour, minute = divmod(minutes, 60)
    suffix = "AM" if hour < 12 else "PM"
    hour12 = hour % 12 or 12
    return f"{hour12}:{minute:02d} {suffix}"


def _is_weekday(day: str) -> bool:
    return datetime.fromisoformat(day).weekday() < 5
