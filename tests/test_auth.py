from pathlib import Path

from fastapi.testclient import TestClient

from mnemos.app import create_app
from mnemos.auth import hash_token
from mnemos.config import EmbedConfig, KeyConfig, QdrantConfig, RerankConfig, Settings


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=str(tmp_path / "data"),
        qdrant=QdrantConfig(path=str(tmp_path / "qdrant")),
        embed=EmbedConfig(url="http://127.0.0.1:9/v1", timeout_s=0.2),
        rerank=RerankConfig(url="http://127.0.0.1:9", timeout_s=0.2),
        keys=[
            KeyConfig(name="hermes", token="hermes-dev-key", banks=["hermes"], scope="agent"),
            KeyConfig(name="admin", token="admin-dev-key", banks=["*"], scope="admin"),
        ],
    )


def test_health_stays_open_and_tokens_are_hashed(tmp_path: Path):
    with TestClient(create_app(_settings(tmp_path))) as client:
        assert client.get("/health").status_code == 200
        assert hash_token("hermes-dev-key") != "hermes-dev-key"
        stored = client.app.state.auth.resolve("hermes-dev-key")
        assert stored is not None and stored.name == "hermes"
        assert client.app.state.auth.resolve("nope") is None


def test_missing_or_wrong_key_is_401_and_other_bank_is_403(tmp_path: Path):
    with TestClient(create_app(_settings(tmp_path))) as client:
        path = "/v1/default/banks/vision/not-a-route"
        assert client.get(path).status_code == 401
        assert client.get(path, headers={"Authorization": "Bearer wrong"}).status_code == 401
        hermes = {"Authorization": "Bearer hermes-dev-key"}
        assert client.get(path, headers=hermes).status_code == 403
        assert client.get("/v1/default/banks/hermes/not-a-route", headers=hermes).status_code == 404
        admin = {"Authorization": "Bearer admin-dev-key"}
        assert client.get("/v1/default/banks/vision/not-a-route", headers=admin).status_code == 404
        assert client.post("/mcp/admin", headers=hermes).status_code == 403
        assert client.post("/mcp/admin", headers=admin).status_code == 404
