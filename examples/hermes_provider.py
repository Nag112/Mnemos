"""Thin Hermes hook. The elephant rules live in the service; this only wires HTTP.

Hermes config, once cut over:

    memory.provider: mnemos

Rolling back is `memory.provider: elephant`.

Skip both calls when agent_context is not primary (cron, subagents, flushes).
If Mnemos is down, prefetch returns "" after 800 ms and turns are queued locally.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx


class MnemosProvider:
    def __init__(self, base_url: str, token: str, bank: str = "hermes", timeout: float = 0.8, queue_path: Path | None = None):
        self.base_url = base_url.rstrip("/")
        self.bank = bank
        self.timeout = timeout
        self.queue_path = queue_path
        self._http = httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {token}"},
            timeout=timeout,
        )

    def close(self) -> None:
        self._http.close()

    def prefetch(self, query: str, recent: list[str] | None = None, now: str | None = None, max_tokens: int = 600) -> str:
        """POST /context. Inject the block unchanged. Empty string means inject nothing."""
        body = {"query": query, "recent": (recent or [])[-2:], "max_tokens": max_tokens}
        if now:
            body["now"] = now
        try:
            response = self._http.post(f"/v1/default/banks/{self.bank}/context", json=body)
            response.raise_for_status()
            return response.json().get("block") or ""
        except Exception:
            return ""

    def sync_turn(self, session_id: str, at: str, user: str, assistant: str) -> None:
        """POST /turns with the user text and the final assistant text. No tool output."""
        payload = {
            "session_id": session_id,
            "agent": "hermes",
            "at": at,
            "user": user,
            "assistant": assistant,
        }
        try:
            response = self._http.post(f"/v1/default/banks/{self.bank}/turns", json=payload)
            response.raise_for_status()
            self.flush_queue()
        except Exception:
            self._enqueue(payload)

    def on_session_end(self, session_id: str) -> None:
        """POST /episodes/flush. Also call this on /new and on session switch with reset."""
        try:
            self._http.post(
                f"/v1/default/banks/{self.bank}/episodes/flush",
                json={"session_id": session_id},
                timeout=30,
            )
        except Exception:
            return

    def memory_save(self, content: str) -> dict:
        response = self._http.post(
            f"/v1/default/banks/{self.bank}/memories",
            json={"text": content},
            timeout=30,
        )
        response.raise_for_status()
        return response.json()

    def _enqueue(self, payload: dict) -> None:
        if self.queue_path is None:
            return
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        existing = []
        if self.queue_path.exists():
            existing = json.loads(self.queue_path.read_text() or "[]")
        existing.append(payload)
        self.queue_path.write_text(json.dumps(existing))

    def flush_queue(self) -> None:
        if self.queue_path is None or not self.queue_path.exists():
            return
        pending = json.loads(self.queue_path.read_text() or "[]")
        kept = []
        for payload in pending:
            try:
                response = self._http.post(f"/v1/default/banks/{self.bank}/turns", json=payload)
                response.raise_for_status()
            except Exception:
                kept.append(payload)
        if kept:
            self.queue_path.write_text(json.dumps(kept))
        else:
            self.queue_path.unlink(missing_ok=True)
