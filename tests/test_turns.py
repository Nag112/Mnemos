from pathlib import Path

from fastapi.testclient import TestClient

from mnemos.app import create_app
from tests.support import offline_settings

JWT = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxIn0.dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"


def test_post_turn_returns_202_and_stores_no_secret(tmp_path: Path):
    app = create_app(offline_settings(tmp_path))
    with TestClient(app) as client:
        response = client.post(
            "/v1/default/banks/hermes/turns",
            headers={"Authorization": "Bearer hermes-dev-key"},
            json={
                "session_id": "20261207_094903_f7775d82",
                "agent": "hermes",
                "at": "2026-12-07T22:59:39+05:30",
                "user": f"We need to buy a pure cotton balaclava. token {JWT}",
                "assistant": "Look for merino wool or cotton.",
            },
        )
        assert response.status_code == 202
        body = response.json()
        assert isinstance(body["turn_id"], int)
        assert body["open_turns"] == 1
        stored = client.app.state.runtime.buffer.get_turn(body["turn_id"])
        assert stored is not None
        assert JWT not in stored.user_text
        assert stored.agent == "hermes"
        assert "[redacted]" in stored.user_text
