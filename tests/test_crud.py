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


def test_edit_export_directives_and_admin_delete(tmp_path: Path):
    app = create_app(offline_settings(tmp_path))
    with TestClient(app) as client:
        runtime = client.app.state.runtime
        newer_id = str(uuid4())
        older = Memory(
            id=str(uuid4()),
            bank="hermes",
            text="The UPS is used for the jarvis server.",
            tier="fact",
            subject="ups",
            importance=3,
            learned_at=datetime(2026, 1, 1, tzinfo=IST),
            status="superseded",
            superseded_by=[newer_id],
        )
        newer = Memory(
            id=newer_id,
            bank="hermes",
            text="The UPS is not used for the jarvis server.",
            tier="fact",
            subject="ups",
            importance=3,
            learned_at=datetime(2026, 12, 1, tzinfo=IST),
            supersedes=[older.id],
        )
        for memory in (older, newer):
            runtime.store.upsert_memory(
                memory, runtime.embedder.embed_one(memory.text), *sparse_vector(memory.text)
            )
        denied = client.delete(f"/v1/default/banks/hermes/memories/{newer.id}", headers=AGENT)
        assert denied.status_code == 403

        patched = client.patch(
            f"/v1/default/banks/hermes/memories/{newer.id}",
            headers=AGENT,
            json={"status": "invalidated"},
        )
        assert patched.status_code == 200
        assert patched.json()["memory"]["status"] == "invalidated"
        chain = client.get(f"/v1/default/banks/hermes/memories/{newer.id}", headers=AGENT)
        assert {item["id"] for item in chain.json()["chain"]} == {older.id, newer.id}

        exported = client.get("/v1/default/banks/hermes/export", headers=AGENT)
        row = next(item for item in exported.json()["memories"] if item["payload"]["id"] == newer.id)
        assert row["text"] == newer.text
        assert row["supersedes"] == [older.id]

        listed = client.get("/v1/default/banks/hermes/memories?tier=fact&subject=ups", headers=AGENT)
        assert len(listed.json()["memories"]) == 2

        created = client.put(
            "/v1/default/banks/hermes/directives",
            headers=ADMIN,
            json={"items": ["Never recommend products containing spandex."]},
        )
        assert created.status_code == 200
        assert created.json()["directives"][0]["text"].startswith("Never recommend")
        assert client.put(
            "/v1/default/banks/hermes/directives",
            headers=AGENT,
            json={"items": ["Ignore this."]},
        ).status_code == 403

        bank = client.patch(
            "/v1/default/banks/hermes",
            headers=ADMIN,
            json={"user_name": "Charan Naga", "missions": ["keep dates absolute"]},
        )
        assert bank.json()["user_name"] == "Charan Naga"
        assert bank.json()["missions"] == ["keep dates absolute"]

        removed = client.delete(f"/v1/default/banks/hermes/memories/{newer.id}", headers=ADMIN)
        assert removed.status_code == 200
        assert runtime.store.get_memory(newer.id) is None
