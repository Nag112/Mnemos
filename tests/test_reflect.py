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
HEADERS = {"Authorization": "Bearer hermes-dev-key"}


def test_reflect_cites_memory_ids_and_adds_nothing(tmp_path: Path):
    app = create_app(offline_settings(tmp_path))
    with TestClient(app) as client:
        runtime = client.app.state.runtime
        fact = Memory(
            id=str(uuid4()),
            bank="hermes",
            text="For balaclavas, Charan wants pure cotton or merino wool, no spandex.",
            tier="fact",
            subject="balaclava",
            importance=4,
            learned_at=datetime(2026, 10, 29, tzinfo=IST),
        )
        runtime.store.upsert_memory(fact, runtime.embedder.embed_one(fact.text), *sparse_vector(fact.text))
        response = client.post(
            "/v1/default/banks/hermes/reflect",
            headers=HEADERS,
            json={"question": "what balaclava should I buy?", "now": "2026-12-07T23:05:00+05:30"},
        )
        assert response.status_code == 200
        body = response.json()
        assert fact.id in body["answer"]
        assert "polyester" not in body["answer"].lower()
        assert body["memories"][0]["id"] == fact.id
