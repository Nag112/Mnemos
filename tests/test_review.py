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


def test_review_page_lists_and_invalidate_changes_status(tmp_path: Path):
    app = create_app(offline_settings(tmp_path))
    with TestClient(app) as client:
        page = client.get("/review")
        assert page.status_code == 200
        assert "Memory ledger" in page.text
        assert "Nothing in this bank matches." in page.text
        assert "Reading the bank" in page.text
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
        listed = client.get(
            "/v1/default/banks/hermes/memories?tier=fact&subject=balaclava",
            headers={"Authorization": "Bearer hermes-dev-key"},
        )
        assert listed.json()["memories"][0]["text"].startswith("For balaclavas")
        changed = client.patch(
            f"/v1/default/banks/hermes/memories/{fact.id}",
            headers={"Authorization": "Bearer hermes-dev-key"},
            json={"status": "invalidated"},
        )
        assert changed.status_code == 200
        assert runtime.store.get_memory(fact.id).status == "invalidated"
