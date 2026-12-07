from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient

from mnemos.app import create_app
from mnemos.config import EmbedConfig, KeyConfig, QdrantConfig, RerankConfig, Settings
from mnemos.records import Memory
from mnemos.sparse import sparse_vector

IST = ZoneInfo("Asia/Kolkata")


def test_context_and_recall_match_the_hindsight_shape(tmp_path: Path):
    settings = Settings(
        data_dir=str(tmp_path / "data"),
        qdrant=QdrantConfig(path=str(tmp_path / "qdrant")),
        embed=EmbedConfig(url="http://127.0.0.1:9/v1", timeout_s=0.2),
        rerank=RerankConfig(url="http://127.0.0.1:9", timeout_s=0.2),
        keys=[KeyConfig(name="hermes", token="hermes-dev-key", banks=["hermes"], scope="agent")],
    )
    app = create_app(settings)
    fact = Memory(
        id=str(uuid4()),
        bank="hermes",
        text="For balaclavas, Charan wants pure cotton or merino wool, no spandex or lycra.",
        tier="fact",
        category="preference",
        subject="balaclava",
        importance=4,
        learned_at=datetime(2026, 10, 29, 9, 0, tzinfo=IST),
    )
    headers = {"Authorization": "Bearer hermes-dev-key"}
    with TestClient(app) as client:
        runtime = app.state.runtime
        runtime.store.upsert_memory(
            fact,
            runtime.embedder.embed_one(fact.text),
            *sparse_vector(fact.text),
        )
        response = client.post(
            "/v1/default/banks/hermes/context",
            headers=headers,
            json={
                "query": "what balaclava should I buy?",
                "recent": ["We were looking at winter gear."],
                "max_tokens": 600,
                "now": "2026-12-07T23:05:00+05:30",
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert "balaclavas" in body["block"]
        assert "Now: Monday 2026-12-07 23:05 IST." in body["block"]
        assert body["memories"][0]["id"] == fact.id
        assert body["memories"][0]["tier"] == "fact"
        assert body["memories"][0]["learned_at"] == "2026-10-29"
        assert isinstance(body["latency_ms"], int)
        assert body["latency_ms"] < 500
        assert runtime.store.get_memory(fact.id).recall_count == 1

        small = client.post(
            "/v1/default/banks/hermes/context",
            headers=headers,
            json={"query": "thanks", "now": "2026-12-07T23:06:00+05:30"},
        )
        assert small.status_code == 200
        assert small.json()["block"] == ""

        listed = client.post(
            "/v1/default/banks/hermes/memories/recall",
            headers=headers,
            json={"query": "balaclava", "types": ["fact", "event"], "limit": 10, "include_superseded": False},
        )
        assert listed.status_code == 200
        hit = listed.json()["results"][0]
        assert hit["subject"] == "balaclava"
        assert hit["tier"] == "fact"
        assert hit["occurred_at"] is None
