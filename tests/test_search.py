from datetime import datetime, timedelta, timezone
from uuid import uuid4

from mnemos.config import EmbedConfig
from mnemos.embed import Embedder
from mnemos.records import Memory
from mnemos.search import active_directives, hybrid_search
from mnemos.sparse import sparse_vector
from mnemos.store import Store


def _memory(**kwargs) -> Memory:
    base = dict(
        id=str(uuid4()),
        bank="hermes",
        category="general",
        importance=3,
        learned_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        status="active",
    )
    base.update(kwargs)
    return Memory(**base)


def test_expired_note_is_excluded_and_directives_are_fetched(tmp_path):
    store = Store(path=str(tmp_path / "qdrant"))
    embedder = Embedder(EmbedConfig(url="http://127.0.0.1:9/v1", timeout_s=0.2))
    store.ensure(embedder.dim)
    now = datetime(2026, 12, 7, 18, 0, tzinfo=timezone.utc)

    fact = _memory(
        text="For balaclavas, Charan wants pure cotton or merino wool, no spandex.",
        tier="fact",
        subject="balaclava",
        category="preference",
    )
    expired = _memory(
        text="Charan swiped into the office at 11:30 AM on 2026-12-06.",
        tier="note",
        subject="office swipe",
        expires_at=now - timedelta(hours=5),
    )
    directive = _memory(
        text="Never recommend products containing spandex.",
        tier="directive",
        subject="spandex",
        category="rule",
    )
    for memory in (fact, expired, directive):
        dense = embedder.embed_one(memory.text)
        indices, values = sparse_vector(memory.text)
        store.upsert_memory(memory, dense, indices, values)

    found = hybrid_search(store, embedder, bank="hermes", query="what balaclava should I buy", now=now)
    ids = [memory.id for memory in found]
    assert fact.id in ids
    assert expired.id not in ids
    directives = active_directives(store, "hermes")
    assert [memory.id for memory in directives] == [directive.id]
    store.close()
    embedder.close()
