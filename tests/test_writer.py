from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient

from mnemos.app import create_app
from mnemos.store import list_filter
from tests.support import offline_settings

IST = ZoneInfo("Asia/Kolkata")
HEADERS = {"Authorization": "Bearer hermes-dev-key"}


def test_episode_keeps_a_fact_and_a_dated_event_without_the_assistant(tmp_path: Path):
    app = create_app(offline_settings(tmp_path))
    with TestClient(app) as client:
        turns = [
            (
                "2026-12-07T22:59:39+05:30",
                "For balaclavas, I want plastic-free fabric: pure cotton or merino wool, no spandex or lycra.",
                "Look for polyester too.",
            ),
            (
                "2026-12-07T23:10:00+05:30",
                "Tomorrow I am traveling to Hyderabad until next Saturday for cousin Ravi's wedding.",
                "I will pack polyester socks.",
            ),
        ]
        for at, user, assistant in turns:
            response = client.post(
                "/v1/default/banks/hermes/turns",
                headers=HEADERS,
                json={
                    "session_id": "balaclava",
                    "agent": "hermes",
                    "at": at,
                    "user": user,
                    "assistant": assistant,
                },
            )
            assert response.status_code == 202
        flushed = client.post(
            "/v1/default/banks/hermes/episodes/flush",
            headers=HEADERS,
            json={"session_id": "balaclava"},
        )
        assert flushed.status_code == 200
        runtime = client.app.state.runtime
        memories = runtime.store.scroll(list_filter("hermes", status="active"))
        texts = [memory.text for memory in memories]
        joined = "\n".join(texts)
        assert "polyester" not in joined.lower()
        assert "tomorrow" not in joined.lower()
        assert "saturday" not in joined.lower()
        fact = next(memory for memory in memories if memory.tier == "fact")
        event = next(memory for memory in memories if memory.tier == "event")
        assert "Charan wants" in fact.text
        assert "balaclava" in fact.text.lower()
        assert fact.subject == "balaclava"
        assert fact.entities == []
        assert "2026-12-08" in event.text
        assert "2026-12-12" in event.text
        assert "Hyderabad" in event.text
        assert event.occurred_at is not None
        assert event.occurred_at.astimezone(IST).date().isoformat() == "2026-12-08"
        episode = runtime.store.scroll_episodes("hermes")[0]
        assert set(episode["memory_ids"]) == {fact.id, event.id}
        assert datetime.fromisoformat("2026-12-07T23:10:00+05:30")
