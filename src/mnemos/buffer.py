"""SQLite episode buffer. Turns, claims, and pattern samples survive restarts."""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Turn:
    id: int
    bank: str
    session_id: str
    agent: str
    at: str
    user_text: str
    assistant_text: str
    status: str
    attempts: int
    episode_id: str | None


@dataclass
class PatternSample:
    id: int
    bank: str
    pattern: str
    day: str
    note_id: str | None
    text: str
    created_at: str


class Buffer:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._migrate()

    def close(self) -> None:
        self._conn.close()

    def _migrate(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                bank TEXT NOT NULL,
                session_id TEXT NOT NULL,
                agent TEXT NOT NULL,
                at TEXT NOT NULL,
                user_text TEXT NOT NULL,
                assistant_text TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'open',
                attempts INTEGER NOT NULL DEFAULT 0,
                episode_id TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_turns_open ON turns (bank, session_id, status);
            CREATE TABLE IF NOT EXISTS pattern_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                bank TEXT NOT NULL,
                pattern TEXT NOT NULL,
                day TEXT NOT NULL,
                note_id TEXT,
                text TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_samples_pattern ON pattern_samples (bank, pattern, day);
            CREATE TABLE IF NOT EXISTS injections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                bank TEXT NOT NULL,
                query TEXT NOT NULL,
                memory_ids TEXT NOT NULL,
                latency_ms INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS review_flags (
                memory_id TEXT PRIMARY KEY,
                bank TEXT NOT NULL,
                reason TEXT NOT NULL,
                flagged_at TEXT NOT NULL
            );
            """
        )

    def append_turn(
        self,
        *,
        bank: str,
        session_id: str,
        agent: str,
        at: str,
        user_text: str,
        assistant_text: str,
    ) -> Turn:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO turns (bank, session_id, agent, at, user_text, assistant_text, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 'open', ?)
                """,
                (bank, session_id, agent, at, user_text, assistant_text, _utc_now()),
            )
            return self._turn(self._conn.execute("SELECT * FROM turns WHERE id = ?", (cur.lastrowid,)).fetchone())

    def get_turn(self, turn_id: int) -> Turn | None:
        row = self._conn.execute("SELECT * FROM turns WHERE id = ?", (turn_id,)).fetchone()
        return self._turn(row) if row else None

    def open_turns(self, bank: str, session_id: str | None = None) -> list[Turn]:
        if session_id is None:
            rows = self._conn.execute(
                "SELECT * FROM turns WHERE bank = ? AND status = 'open' ORDER BY id",
                (bank,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM turns WHERE bank = ? AND session_id = ? AND status = 'open' ORDER BY id",
                (bank, session_id),
            ).fetchall()
        return [self._turn(row) for row in rows]

    def open_count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS n FROM turns WHERE status = 'open'").fetchone()
        return int(row["n"])

    def oldest_open_at(self) -> str | None:
        row = self._conn.execute(
            "SELECT MIN(at) AS at FROM turns WHERE status = 'open'"
        ).fetchone()
        return row["at"] if row and row["at"] else None

    def recent_done(self, bank: str, session_id: str, limit: int) -> list[Turn]:
        rows = self._conn.execute(
            """
            SELECT * FROM turns
            WHERE bank = ? AND session_id = ? AND status = 'done'
            ORDER BY id DESC LIMIT ?
            """,
            (bank, session_id, limit),
        ).fetchall()
        return [self._turn(row) for row in reversed(rows)]

    def claim_turns(self, turn_ids: list[int], episode_id: str) -> list[Turn]:
        """Atomically move open turns to claimed. Another worker gets nothing."""
        if not turn_ids:
            return []
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                placeholders = ",".join("?" for _ in turn_ids)
                rows = self._conn.execute(
                    f"SELECT * FROM turns WHERE id IN ({placeholders}) AND status = 'open' ORDER BY id",
                    turn_ids,
                ).fetchall()
                claimed_ids = [int(row["id"]) for row in rows]
                if claimed_ids:
                    held = ",".join("?" for _ in claimed_ids)
                    self._conn.execute(
                        f"UPDATE turns SET status = 'claimed', episode_id = ? WHERE id IN ({held})",
                        [episode_id, *claimed_ids],
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return [self._turn(row) for row in rows]

    def release_claim(self, turn_ids: list[int]) -> None:
        if not turn_ids:
            return
        with self._lock:
            placeholders = ",".join("?" for _ in turn_ids)
            self._conn.execute(
                f"""
                UPDATE turns
                SET status = 'open', episode_id = NULL, attempts = attempts + 1
                WHERE id IN ({placeholders}) AND status = 'claimed'
                """,
                turn_ids,
            )

    def mark_done(self, turn_ids: list[int]) -> None:
        if not turn_ids:
            return
        with self._lock:
            placeholders = ",".join("?" for _ in turn_ids)
            self._conn.execute(
                f"UPDATE turns SET status = 'done' WHERE id IN ({placeholders})",
                turn_ids,
            )

    def mark_failed(self, turn_ids: list[int]) -> None:
        if not turn_ids:
            return
        with self._lock:
            placeholders = ",".join("?" for _ in turn_ids)
            self._conn.execute(
                f"UPDATE turns SET status = 'failed' WHERE id IN ({placeholders})",
                turn_ids,
            )

    def delete_done_before(self, created_before: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM turns WHERE status = 'done' AND created_at < ?",
                (created_before,),
            )
            return cur.rowcount

    def add_sample(self, *, bank: str, pattern: str, day: str, text: str, note_id: str | None) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO pattern_samples (bank, pattern, day, note_id, text, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (bank, pattern, day, note_id, text, _utc_now()),
            )

    def samples(self, bank: str, pattern: str) -> list[PatternSample]:
        rows = self._conn.execute(
            "SELECT * FROM pattern_samples WHERE bank = ? AND pattern = ? ORDER BY day, id",
            (bank, pattern),
        ).fetchall()
        return [
            PatternSample(
                id=int(row["id"]),
                bank=row["bank"],
                pattern=row["pattern"],
                day=row["day"],
                note_id=row["note_id"],
                text=row["text"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def pattern_keys(self) -> list[tuple[str, str]]:
        rows = self._conn.execute(
            "SELECT DISTINCT bank, pattern FROM pattern_samples ORDER BY bank, pattern"
        ).fetchall()
        return [(row["bank"], row["pattern"]) for row in rows]

    def distinct_sample_days(self, bank: str, pattern: str) -> list[str]:
        rows = self._conn.execute(
            """
            SELECT DISTINCT day FROM pattern_samples
            WHERE bank = ? AND pattern = ? ORDER BY day
            """,
            (bank, pattern),
        ).fetchall()
        return [row["day"] for row in rows]

    def log_injection(self, bank: str, query: str, memory_ids: list[str], latency_ms: int) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO injections (bank, query, memory_ids, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (bank, query, ",".join(memory_ids), latency_ms, _utc_now()),
            )

    def flag(self, memory_id: str, bank: str, reason: str, at: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO review_flags (memory_id, bank, reason, flagged_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(memory_id) DO UPDATE SET reason = excluded.reason, flagged_at = excluded.flagged_at
                """,
                (memory_id, bank, reason, at),
            )

    def flags(self, bank: str | None = None) -> list[dict]:
        if bank is None:
            rows = self._conn.execute("SELECT * FROM review_flags ORDER BY flagged_at").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM review_flags WHERE bank = ? ORDER BY flagged_at",
                (bank,),
            ).fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def _turn(row: sqlite3.Row) -> Turn:
        return Turn(
            id=int(row["id"]),
            bank=row["bank"],
            session_id=row["session_id"],
            agent=row["agent"],
            at=row["at"],
            user_text=row["user_text"],
            assistant_text=row["assistant_text"],
            status=row["status"],
            attempts=int(row["attempts"]),
            episode_id=row["episode_id"],
        )
