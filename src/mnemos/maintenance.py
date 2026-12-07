"""Nightly upkeep: expire notes, drop old ones, merge twins, flag stale memories."""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone

from mnemos.habits import learn_habits


def run_maintenance(runtime, now: datetime) -> dict:
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    expired = _expire_notes(runtime, now)
    deleted = _delete_old_notes(runtime, now)
    merged = _merge_duplicates(runtime, now)
    flagged = _flag_stale(runtime, now)
    learn_habits(runtime, now)
    _drop_old_turns(runtime, now)
    return {"expired": expired, "deleted": deleted, "merged": merged, "flagged": flagged}


def _expire_notes(runtime, now: datetime) -> int:
    notes = runtime.store.scroll(_tier_status("note", "active"), limit=500)
    count = 0
    for note in notes:
        if note.expires_at is not None and _aware(note.expires_at, now) <= now:
            runtime.store.patch_memory(note.id, {"status": "expired"})
            count += 1
    return count


def _delete_old_notes(runtime, now: datetime) -> int:
    keep = timedelta(days=runtime.settings.habits.keep_days)
    notes = runtime.store.scroll(_tier_status("note", "expired"), limit=500)
    count = 0
    for note in notes:
        if note.expires_at is None:
            continue
        if now - _aware(note.expires_at, now) > keep:
            runtime.store.delete_memory(note.id)
            count += 1
    return count


def _merge_duplicates(runtime, now: datetime) -> int:
    active = runtime.store.scroll(_status("active"), limit=300)
    merged = 0
    seen: set[str] = set()
    threshold = runtime.settings.consolidate.duplicate_cosine
    for index, left in enumerate(active):
        if left.id in seen or left.status != "active":
            continue
        left_vector = runtime.embedder.embed_one(left.text)
        for right in active[index + 1 :]:
            if right.id in seen or right.bank != left.bank:
                continue
            score = sum(a * b for a, b in zip(left_vector, runtime.embedder.embed_one(right.text), strict=False))
            if score < threshold:
                continue
            newer, older = (left, right) if _aware(left.learned_at, now) >= _aware(right.learned_at, now) else (right, left)
            runtime.store.patch_memory(
                older.id,
                {"status": "superseded", "superseded_by": [*older.superseded_by, newer.id]},
            )
            runtime.store.patch_memory(newer.id, {"supersedes": [*newer.supersedes, older.id]})
            seen.add(older.id)
            merged += 1
    return merged


def _flag_stale(runtime, now: datetime) -> int:
    horizon = now - timedelta(days=runtime.settings.maintenance.stale_days)
    active = runtime.store.scroll(_status("active"), limit=500)
    count = 0
    for memory in active:
        if memory.importance > runtime.settings.maintenance.stale_importance_max:
            continue
        if memory.recall_count:
            continue
        if _aware(memory.learned_at, now) > horizon:
            continue
        runtime.buffer.flag(memory.id, memory.bank, "never recalled in 180 days", now.isoformat())
        count += 1
    return count


def _drop_old_turns(runtime, now: datetime) -> None:
    cutoff = (now - timedelta(days=runtime.settings.episodes.raw_turn_keep_days)).isoformat()
    runtime.buffer.delete_done_before(cutoff)


def _tier_status(tier: str, status: str):
    return _fields([("tier", tier), ("status", status)])


def _status(status: str):
    return _fields([("status", status)])


def _fields(pairs: list[tuple[str, str]]):
    from mnemos.store import FieldCondition, Filter, MatchValue

    return Filter(must=[FieldCondition(key=key, match=MatchValue(value=value)) for key, value in pairs])


def _aware(value: datetime, now: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=now.tzinfo)
    return value


class MaintenanceScheduler:
    """Runs the nightly job once, at 03:00 in each bank's timezone."""

    def __init__(self, runtime):
        self.runtime = runtime
        self._ran: dict[str, str] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="mnemos-nightly", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    def tick(self, now: datetime) -> None:
        from zoneinfo import ZoneInfo

        for bank, profile in self.runtime.settings.banks.items():
            local = now.astimezone(ZoneInfo(profile.timezone))
            if local.hour != self.runtime.settings.maintenance.hour:
                continue
            if local.minute >= 10:
                continue
            key = local.date().isoformat()
            if self._ran.get(bank) == key:
                continue
            run_maintenance(self.runtime, now)
            self._ran[bank] = key

    def _loop(self) -> None:
        while not self._stop.wait(30):
            try:
                self.tick(datetime.now(timezone.utc))
            except Exception:
                continue
