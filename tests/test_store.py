from datetime import datetime, timezone
from uuid import uuid4

from mnemos.records import Memory
from mnemos.store import Store


def test_memory_round_trip(tmp_path):
    store = Store(path=str(tmp_path / "qdrant"))
    store.ensure(8)
    memory = Memory(
        id=str(uuid4()),
        bank="hermes",
        text="For balaclavas, Charan wants pure cotton or merino wool.",
        tier="fact",
        category="preference",
        subject="balaclava",
        entities=["Charan"],
        importance=4,
        learned_at=datetime(2026, 10, 29, tzinfo=timezone.utc),
        source={"agent": "hermes", "episode_id": "ep-1", "turn_ids": [1]},
    )
    store.upsert_memory(memory, [0.2] * 8, [3, 9], [0.4, 0.6])
    loaded = store.get_memory(memory.id)
    assert loaded is not None
    assert loaded.text == memory.text
    assert loaded.tier == "fact"
    assert loaded.subject == "balaclava"
    assert loaded.entities == ["Charan"]
    assert loaded.importance == 4
    assert loaded.source["episode_id"] == "ep-1"
    assert loaded.learned_at == memory.learned_at
    store.close()
