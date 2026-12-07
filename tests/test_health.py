from pathlib import Path

from fastapi.testclient import TestClient

from mnemos.app import create_app
from mnemos.config import Settings, load_settings


def test_health_ok_without_backing_services():
    client = TestClient(create_app(Settings()))
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "mnemos"


def test_example_config_loads():
    root = Path(__file__).resolve().parents[1]
    settings = load_settings(root / "config.example.yaml")
    assert settings.server.port == 8890
    assert settings.banks["hermes"].timezone == "Asia/Kolkata"
    assert settings.banks["hermes"].day_ends_at_hour == 4
    assert settings.episodes.idle_minutes == 20
    assert settings.episodes.max_turns == 16
    assert settings.recall.max_tokens == 600
    assert settings.recall.rerank_threshold == 0.25
    assert settings.habits.min_days == 5
    assert settings.embed.model == "google/embeddinggemma-2"
    assert settings.writer.model == "qwen4-35b-a3b"
