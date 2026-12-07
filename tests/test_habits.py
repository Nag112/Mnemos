from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient

from mnemos.app import create_app
from mnemos.habits import learn_habits
from mnemos.store import list_filter
from tests.support import offline_settings

IST = ZoneInfo("Asia/Kolkata")
HEADERS = {"Authorization": "Bearer hermes-dev-key"}


def test_five_swipe_days_become_one_habit(tmp_path: Path):
    app = create_app(offline_settings(tmp_path))
    times = ["11:30 AM", "11:45 AM", "12:00 PM", "12:15 PM", "11:50 AM"]
    with TestClient(app) as client:
        for offset, clock in enumerate(times):
            day = 7 + offset  # 2026-12-07 is a Monday
            response = client.post(
                "/v1/default/banks/hermes/turns",
                headers=HEADERS,
                json={
                    "session_id": f"swipe-{day}",
                    "agent": "hermes",
                    "at": f"2026-12-{day:02d}T12:30:00+05:30",
                    "user": f"I swiped into the office at {clock}.",
                    "assistant": "Logged.",
                },
            )
            assert response.status_code == 202
            assert client.post(
                "/v1/default/banks/hermes/episodes/flush",
                headers=HEADERS,
                json={"session_id": f"swipe-{day}"},
            ).status_code == 200
        runtime = client.app.state.runtime
        notes = runtime.store.scroll(list_filter("hermes", tier="note"))
        assert len(notes) == 5
        assert all(note.tier == "note" for note in notes)
        now = datetime(2026, 12, 12, 10, 0, tzinfo=IST)
        written = learn_habits(runtime, now)
        assert len(written) == 1
        habit = runtime.store.get_memory(written[0])
        assert habit is not None
        assert habit.tier == "habit"
        assert habit.text == "Charan usually swipes in between 11:30 AM and 12:15 PM on weekdays."
        assert learn_habits(runtime, now) == []
        facts = runtime.store.scroll(list_filter("hermes", tier="fact", status="active"))
        assert all("swiped" not in fact.text for fact in facts)
