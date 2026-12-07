from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient

from mnemos.app import create_app
from mnemos.maintenance import run_maintenance
from mnemos.records import Memory
from mnemos.sparse import sparse_vector
from mnemos.store import list_filter
from tests.support import offline_settings

IST = ZoneInfo("Asia/Kolkata")


def _put(runtime, **kwargs) -> Memory:
    kwargs.setdefault("learned_at", datetime(2026, 12, 1, tzinfo=IST))
    memory = Memory(id=str(uuid4()), bank="hermes", **kwargs)
    runtime.store.upsert_memory(memory, runtime.embedder.embed_one(memory.text), *sparse_vector(memory.text))
    return memory


def test_nightly_job_expires_deletes_merges_and_flags(tmp_path: Path):
    app = create_app(offline_settings(tmp_path))
    now = datetime(2026, 12, 7, 3, 0, tzinfo=IST)
    with TestClient(app) as client:
        runtime = client.app.state.runtime
        fresh = _put(
            runtime,
            text="Charan is at the office desk right now.",
            tier="note",
            subject="office",
            importance=2,
            expires_at=now - timedelta(hours=2),
        )
        ancient = _put(
            runtime,
            text="Charan was in the lobby for a badge photo.",
            tier="note",
            subject="lobby",
            importance=2,
            status="expired",
            expires_at=now - timedelta(days=31),
            learned_at=now - timedelta(days=40),
        )
        _put(
            runtime,
            text="Charan keeps the jarvis UPS on the bottom shelf.",
            tier="fact",
            subject="ups shelf",
            importance=3,
            learned_at=now - timedelta(days=10),
        )
        _put(
            runtime,
            text="Charan keeps the jarvis UPS on the bottom shelf.",
            tier="fact",
            subject="ups shelf",
            importance=3,
            learned_at=now - timedelta(days=1),
        )
        stale = _put(
            runtime,
            text="Charan once tried a wool sample.",
            tier="fact",
            subject="wool sample",
            importance=2,
            learned_at=now - timedelta(days=200),
        )
        run_maintenance(runtime, now)
        assert runtime.store.get_memory(fresh.id).status == "expired"
        assert runtime.store.get_memory(ancient.id) is None
        assert runtime.store.get_memory(stale.id).status == "active"
        assert runtime.buffer.flags("hermes")[0]["memory_id"] == stale.id
        statuses = sorted(
            memory.status
            for memory in runtime.store.scroll(list_filter("hermes", subject="ups shelf"))
        )
        assert statuses == ["active", "superseded"]
