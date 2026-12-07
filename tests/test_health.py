from pathlib import Path

from fastapi.testclient import TestClient

from mnemos.app import create_app
from mnemos.config import EmbedConfig, QdrantConfig, RerankConfig, Settings, load_settings


def _offline(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=str(tmp_path / "data"),
        qdrant=QdrantConfig(path=str(tmp_path / "qdrant")),
        embed=EmbedConfig(url="http://127.0.0.1:9/v1", timeout_s=0.2),
        rerank=RerankConfig(url="http://127.0.0.1:9", timeout_s=0.2),
    )


def test_health_ok_without_backing_services(tmp_path: Path):
    with TestClient(create_app(_offline(tmp_path))) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "mnemos"
    assert body["embedder"] == "local"
    assert body["qdrant"] == "local"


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
