"""Close an episode when the conversation settles, and never double-claim turns."""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from mnemos.buffer import Turn


@dataclass
class _Job:
    episode_id: str
    bank: str
    session_id: str
    trigger: str
    turn_ids: list[int]
    context_ids: list[int]


class EpisodeService:
    def __init__(self, runtime):
        self.runtime = runtime
        self._queue: queue.Queue[_Job | None] = queue.Queue()
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._loop, name="mnemos-episodes", daemon=True)
        self._idle = threading.Thread(target=self._idle_loop, name="mnemos-idle", daemon=True)
        self._worker.start()
        self._idle.start()

    def stop(self) -> None:
        self._stop.set()
        self._queue.put(None)
        self._worker.join(timeout=2)
        self._idle.join(timeout=2)

    def drain(self) -> None:
        self._queue.join()

    def after_append(self, turn: Turn) -> None:
        settings = self.runtime.settings.episodes
        idle = timedelta(minutes=settings.idle_minutes)
        opened = self.runtime.buffer.open_turns(turn.bank, turn.session_id)
        earlier = [item for item in opened if item.id != turn.id]
        if earlier:
            gap = _parse(turn.at) - _parse(earlier[-1].at)
            if gap >= idle:
                self.close_turns(earlier, "gap")
        opened = self.runtime.buffer.open_turns(turn.bank, turn.session_id)
        if len(opened) >= settings.max_turns:
            self.close_turns(opened, "window")

    def flush(self, bank: str, session_id: str | None = None) -> None:
        grouped: dict[str, list[Turn]] = {}
        for turn in self.runtime.buffer.open_turns(bank, session_id):
            grouped.setdefault(turn.session_id, []).append(turn)
        for turns in grouped.values():
            self.close_turns(turns, "flush")

    def enqueue_idle(self, now: datetime) -> None:
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        idle = timedelta(minutes=self.runtime.settings.episodes.idle_minutes)
        grouped: dict[tuple[str, str], list[Turn]] = {}
        for turn in self._all_open():
            grouped.setdefault((turn.bank, turn.session_id), []).append(turn)
        for turns in grouped.values():
            last = max(turns, key=lambda item: _parse(item.at))
            if now - _parse(last.at) >= idle:
                self.close_turns(turns, "idle")

    def close_turns(self, turns: list[Turn], trigger: str) -> str | None:
        if not turns:
            return None
        settings = self.runtime.settings.episodes
        episode_id = str(uuid4())
        context = self.runtime.buffer.recent_done(
            turns[0].bank, turns[0].session_id, settings.context_turns
        )
        claimed = self.runtime.buffer.claim_turns([turn.id for turn in turns], episode_id)
        if not claimed:
            return None
        if any(turn.attempts >= settings.max_attempts for turn in claimed):
            self.runtime.buffer.mark_failed([turn.id for turn in claimed])
            return None
        self._queue.put(
            _Job(
                episode_id=episode_id,
                bank=claimed[0].bank,
                session_id=claimed[0].session_id,
                trigger=trigger,
                turn_ids=[turn.id for turn in claimed],
                context_ids=[turn.id for turn in context],
            )
        )
        return episode_id

    def _all_open(self) -> list[Turn]:
        rows = self.runtime.buffer._conn.execute(
            "SELECT * FROM turns WHERE status = 'open' ORDER BY id"
        ).fetchall()
        return [self.runtime.buffer._turn(row) for row in rows]

    def _loop(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                self._run(job)
            finally:
                self._queue.task_done()

    def _idle_loop(self) -> None:
        while not self._stop.wait(5):
            try:
                self.enqueue_idle(datetime.now(timezone.utc))
            except Exception:
                continue

    def _run(self, job: _Job) -> None:
        try:
            with self.runtime.lock:
                self._persist(job)
                self.runtime.buffer.mark_done(job.turn_ids)
            from mnemos.metrics import WRITER_CALLS

            WRITER_CALLS.labels("ok").inc()
        except Exception:
            from mnemos.metrics import WRITER_CALLS

            WRITER_CALLS.labels("error").inc()
            self.runtime.buffer.release_claim(job.turn_ids)
            refreshed = [self.runtime.buffer.get_turn(turn_id) for turn_id in job.turn_ids]
            limit = self.runtime.settings.episodes.max_attempts
            if any(turn and turn.attempts >= limit for turn in refreshed):
                self.runtime.buffer.mark_failed(job.turn_ids)
                return
            reclaimed = self.runtime.buffer.claim_turns(job.turn_ids, job.episode_id)
            if reclaimed:
                self._queue.put(job)

    def _persist(self, job: _Job) -> None:
        hook = getattr(self.runtime, "episode_hook", None)
        if hook is not None:
            hook(job)
        from mnemos.writer import write_episode

        memory_ids, summary = write_episode(self.runtime, job)
        dense = self.runtime.embedder.embed_one(summary or "empty episode")
        self.runtime.store.upsert_episode(
            job.episode_id,
            dense,
            {
                "id": job.episode_id,
                "bank": job.bank,
                "session_id": job.session_id,
                "trigger": job.trigger,
                "turn_ids": job.turn_ids,
                "context_turn_ids": job.context_ids,
                "memory_ids": memory_ids,
                "summary": summary[:500],
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
        )


def _parse(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed
