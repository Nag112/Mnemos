from pathlib import Path

from fastapi.testclient import TestClient

from mnemos.app import create_app
from tests.support import offline_settings


def test_recall_shows_up_in_the_latency_histogram(tmp_path: Path):
    app = create_app(offline_settings(tmp_path))
    with TestClient(app) as client:
        response = client.post(
            "/v1/default/banks/hermes/context",
            headers={"Authorization": "Bearer hermes-dev-key"},
            json={"query": "thanks", "now": "2026-12-07T23:05:00+05:30"},
        )
        assert response.status_code == 200
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "mnemos_recall_latency_seconds" in metrics.text
        assert 'stage="total"' in metrics.text
