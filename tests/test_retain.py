from pathlib import Path

from fastapi.testclient import TestClient

from mnemos.app import create_app
from tests.support import offline_settings

AGENT = {"Authorization": "Bearer hermes-dev-key"}
ADMIN = {"Authorization": "Bearer admin-dev-key"}


def test_retain_rewrites_and_import_consolidates(tmp_path: Path):
    app = create_app(offline_settings(tmp_path))
    raw = "I want a pure cotton balaclava."
    with TestClient(app) as client:
        response = client.post(
            "/v1/default/banks/hermes/memories",
            headers=AGENT,
            json={
                "items": [
                    {
                        "content": raw,
                        "context": "shopping",
                        "tags": ["hindsight"],
                        "timestamp": "2026-12-07T22:59:39+05:30",
                    }
                ]
            },
        )
        assert response.status_code == 200
        stored = response.json()["memories"]
        assert stored
        assert stored[0]["text"] != raw
        assert "Charan" in stored[0]["text"]
        assert raw not in stored[0]["text"]
        episode_id = stored[0]["source"]["episode_id"]
        episode = client.get(f"/v1/default/banks/hermes/episodes/{episode_id}", headers=AGENT)
        assert episode.status_code == 200
        assert episode.json()["turns"][0]["user"] != raw or "Charan" in stored[0]["text"]

        imported = client.post(
            "/v1/default/banks/hermes/import",
            headers=ADMIN,
            json={"memories": [{"text": stored[0]["text"], "tier": "fact", "subject": stored[0]["subject"]}]},
        )
        assert imported.status_code == 200
        assert imported.json()["imported"] == []
        assert client.post(
            "/v1/default/banks/hermes/import",
            headers=AGENT,
            json={"memories": []},
        ).status_code == 403
