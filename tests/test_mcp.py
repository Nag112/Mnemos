from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient

from mnemos.app import create_app
from mnemos.records import Memory
from mnemos.sparse import sparse_vector
from tests.support import offline_settings

IST = ZoneInfo("Asia/Kolkata")
AGENT = {"Authorization": "Bearer hermes-dev-key"}
ADMIN = {"Authorization": "Bearer admin-dev-key"}


def _rpc(client, path, headers, method, params=None, ident=1):
    response = client.post(
        path,
        headers=headers,
        json={"jsonrpc": "2.0", "id": ident, "method": method, "params": params or {}},
    )
    assert response.status_code == 200
    return response.json()


def test_agent_mcp_cannot_hard_delete_and_forget_is_soft(tmp_path: Path):
    app = create_app(offline_settings(tmp_path))
    with TestClient(app) as client:
        runtime = client.app.state.runtime
        fact = Memory(
            id=str(uuid4()),
            bank="hermes",
            text="For balaclavas, Charan wants pure cotton.",
            tier="fact",
            subject="balaclava",
            importance=4,
            learned_at=datetime(2026, 10, 29, tzinfo=IST),
        )
        runtime.store.upsert_memory(fact, runtime.embedder.embed_one(fact.text), *sparse_vector(fact.text))

        init = _rpc(client, "/mcp", AGENT, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "hermes", "version": "1"}})
        assert init["result"]["serverInfo"]["name"] == "mnemos"
        names = [tool["name"] for tool in _rpc(client, "/mcp", AGENT, "tools/list")["result"]["tools"]]
        assert "memory_search" in names
        assert "memory_delete" not in names
        blocked = _rpc(client, "/mcp", AGENT, "tools/call", {"name": "memory_delete", "arguments": {"id": fact.id}})
        assert blocked["result"]["isError"] is True
        assert client.post("/mcp/admin", headers=AGENT, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).status_code == 403

        forgotten = _rpc(
            client, "/mcp", AGENT, "tools/call",
            {"name": "memory_forget", "arguments": {"id": fact.id, "reason": "wrong"}},
        )
        assert forgotten["result"]["isError"] is False
        assert runtime.store.get_memory(fact.id).status == "invalidated"

        admin_tools = [tool["name"] for tool in _rpc(client, "/mcp/admin", ADMIN, "tools/list")["result"]["tools"]]
        assert "memory_delete" in admin_tools
        deleted = _rpc(client, "/mcp/admin", ADMIN, "tools/call", {"name": "memory_delete", "arguments": {"id": fact.id, "bank": "hermes"}})
        assert deleted["result"]["isError"] is False
        assert runtime.store.get_memory(fact.id) is None

        resources = _rpc(client, "/mcp", AGENT, "resources/list")["result"]["resources"]
        assert any(item["uri"] == "memory://hermes/directives" for item in resources)
