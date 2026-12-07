from datetime import datetime, timezone

from mnemos.config import RerankConfig
from mnemos.records import Memory
from mnemos.rerank import Reranker


def _memory(text: str) -> Memory:
    return Memory(
        id=text[:8],
        bank="hermes",
        text=text,
        tier="fact",
        learned_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
    )


def test_local_reranker_prefers_the_relevant_memory():
    reranker = Reranker(RerankConfig(url="http://127.0.0.1:9", timeout_s=0.2))
    relevant = _memory("For balaclavas, Charan wants pure cotton or merino wool.")
    unrelated = _memory("The jarvis host has 30 GB of RAM and a quiet fan curve.")
    ranked = reranker.score("what balaclava should I buy", [unrelated, relevant])
    assert ranked[0][0].text == relevant.text
    assert ranked[0][1] > ranked[1][1]
    assert reranker.mode == "local"
    reranker.close()
