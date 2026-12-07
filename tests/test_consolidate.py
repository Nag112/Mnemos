from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient

from mnemos.app import create_app
from mnemos.records import Memory
from mnemos.sparse import sparse_vector
from mnemos.store import list_filter
from tests.support import offline_settings

IST = ZoneInfo("Asia/Kolkata")
HEADERS = {"Authorization": "Bearer hermes-dev-key"}


def _say(client, session: str, at: str, text: str) -> None:
    response = client.post(
        "/v1/default/banks/hermes/turns",
        headers=HEADERS,
        json={"session_id": session, "agent": "hermes", "at": at, "user": text, "assistant": "Ok."},
    )
    assert response.status_code == 202
    flushed = client.post(
        "/v1/default/banks/hermes/episodes/flush",
        headers=HEADERS,
        json={"session_id": session},
    )
    assert flushed.status_code == 200


def test_supersede_skip_and_invalidate(tmp_path: Path):
    app = create_app(offline_settings(tmp_path))
    with TestClient(app) as client:
        runtime = client.app.state.runtime
        merino = Memory(
            id=str(uuid4()),
            bank="hermes",
            text="For balaclavas, Charan prefers merino wool.",
            tier="fact",
            subject="merino",
            importance=3,
            learned_at=datetime(2026, 10, 1, tzinfo=IST),
        )
        runtime.store.upsert_memory(merino, runtime.embedder.embed_one(merino.text), *sparse_vector(merino.text))

        _say(client, "ups", "2026-12-07T10:00:00+05:30", "The UPS is used for the jarvis server.")
        _say(client, "ups", "2026-12-07T11:00:00+05:30", "The UPS is not used for the jarvis server.")
        active = runtime.store.scroll(list_filter("hermes", subject="ups", status="active"))
        superseded = runtime.store.scroll(list_filter("hermes", subject="ups", status="superseded"))
        assert len(active) == 1
        assert "not used" in active[0].text
        assert len(superseded) == 1
        assert active[0].supersedes == [superseded[0].id]
        assert superseded[0].superseded_by == [active[0].id]

        _say(client, "ups", "2026-12-07T12:00:00+05:30", "The UPS is not used for the jarvis server.")
        active_again = runtime.store.scroll(list_filter("hermes", subject="ups", status="active"))
        assert len(active_again) == 1
        assert active_again[0].id == active[0].id
        assert active_again[0].last_confirmed_at is not None

        _say(client, "merino", "2026-12-07T13:00:00+05:30", "The merino preference is no longer true.")
        assert runtime.store.get_memory(merino.id).status == "invalidated"
        leftover = runtime.store.scroll(list_filter("hermes", status="active"))
        assert all("no longer" not in memory.text for memory in leftover)
