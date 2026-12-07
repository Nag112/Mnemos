from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient

from mnemos.app import create_app
from tests.support import offline_settings

IST = ZoneInfo("Asia/Kolkata")
HEADERS = {"Authorization": "Bearer hermes-dev-key"}


def _post(client, session: str, at: datetime, text: str) -> None:
    response = client.post(
        "/v1/default/banks/hermes/turns",
        headers=HEADERS,
        json={
            "session_id": session,
            "agent": "hermes",
            "at": at.isoformat(),
            "user": text,
            "assistant": "Noted.",
        },
    )
    assert response.status_code == 202


def test_flush_and_window_carry_four_context_turns(tmp_path: Path):
    settings = offline_settings(tmp_path)
    settings.episodes.max_turns = 16
    settings.episodes.context_turns = 4
    settings.episodes.idle_minutes = 20
    app = create_app(settings)
    start = datetime(2099, 1, 1, 10, 0, tzinfo=IST)
    with TestClient(app) as client:
        for index in range(16):
            _post(client, "chat", start + timedelta(minutes=index), f"Sentence {index} about the cotton balaclava.")
        client.app.state.runtime.episodes.drain()
        first = client.app.state.runtime.store.scroll_episodes("hermes")
        assert len(first) == 1
        assert first[0]["trigger"] == "window"
        assert len(first[0]["turn_ids"]) == 16
        assert first[0]["context_turn_ids"] == []
        assert client.app.state.runtime.buffer.open_count() == 0

        _post(client, "chat", start + timedelta(minutes=16), "One more sentence about the trip.")
        flushed = client.post(
            "/v1/default/banks/hermes/episodes/flush",
            headers=HEADERS,
            json={"session_id": "chat"},
        )
        assert flushed.status_code == 200
        episodes = client.app.state.runtime.store.scroll_episodes("hermes")
        assert len(episodes) == 2
        follow = next(episode for episode in episodes if episode["trigger"] == "flush")
        assert len(follow["context_turn_ids"]) == 4
        assert client.app.state.runtime.buffer.open_count() == 0


def test_quiet_period_closes_the_episode(tmp_path: Path):
    settings = offline_settings(tmp_path)
    settings.episodes.idle_minutes = 20
    app = create_app(settings)
    with TestClient(app) as client:
        at = datetime(2099, 3, 1, 9, 0, tzinfo=IST)
        _post(client, "quiet", at, "Charan wants the hair oil combo prepared.")
        runtime = client.app.state.runtime
        runtime.episodes.enqueue_idle(at + timedelta(minutes=21))
        runtime.episodes.drain()
        assert runtime.buffer.open_count() == 0
        episodes = runtime.store.scroll_episodes("hermes")
        assert episodes[0]["trigger"] == "idle"


def test_failed_writer_retries_then_gives_up(tmp_path: Path):
    settings = offline_settings(tmp_path)
    settings.episodes.max_attempts = 2
    app = create_app(settings)
    with TestClient(app) as client:
        runtime = client.app.state.runtime

        def explode(_job):
            raise RuntimeError("writer down")

        runtime.episode_hook = explode
        _post(client, "retry", datetime(2099, 4, 1, 9, 0, tzinfo=IST), "Remember the cotton balaclava.")
        runtime.episodes.flush("hermes", "retry")
        runtime.episodes.drain()
        turn = runtime.buffer.open_turns("hermes", "retry")
        assert turn == []
        stored = runtime.buffer._conn.execute(
            "SELECT status, attempts FROM turns"
        ).fetchone()
        assert stored["status"] == "failed"
        assert stored["attempts"] >= 2
