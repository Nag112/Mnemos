from fastapi.testclient import TestClient

from mnemos.app import create_app
from mnemos.auth import hash_token
from mnemos.config import KeyConfig, Settings


def _settings() -> Settings:
    return Settings(
        keys=[
            KeyConfig(name="hermes", token="hermes-dev-key", banks=["hermes"], scope="agent"),
            KeyConfig(name="admin", token="admin-dev-key", banks=["*"], scope="admin"),
        ]
    )


def test_health_stays_open_and_tokens_are_hashed():
    client = TestClient(create_app(_settings()))
    assert client.get("/health").status_code == 200
    assert hash_token("hermes-dev-key") != "hermes-dev-key"
    stored = client.app.state.auth.resolve("hermes-dev-key")
    assert stored is not None and stored.name == "hermes"
    assert client.app.state.auth.resolve("nope") is None


def test_missing_or_wrong_key_is_401_and_other_bank_is_403():
    client = TestClient(create_app(_settings()))
    path = "/v1/default/banks/vision/memories"
    assert client.get(path).status_code == 401
    assert client.get(path, headers={"Authorization": "Bearer wrong"}).status_code == 401
    hermes = {"Authorization": "Bearer hermes-dev-key"}
    assert client.get(path, headers=hermes).status_code == 403
    # Authorized for hermes: auth passes and the route is not built yet.
    assert client.get("/v1/default/banks/hermes/memories", headers=hermes).status_code == 404
    admin = {"Authorization": "Bearer admin-dev-key"}
    assert client.get(path, headers=admin).status_code == 404
    assert client.post("/mcp/admin", headers=hermes).status_code == 403
    assert client.post("/mcp/admin", headers=admin).status_code == 404
