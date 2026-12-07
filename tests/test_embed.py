from mnemos.config import EmbedConfig
from mnemos.embed import Embedder


def test_local_embedder_is_stable_when_the_model_is_down():
    embedder = Embedder(
        EmbedConfig(url="http://127.0.0.1:9/v1", local_fallback=True, local_dim=384, timeout_s=0.2)
    )
    first = embedder.embed_one("pure cotton balaclava")
    second = embedder.embed_one("pure cotton balaclava")
    other = embedder.embed_one("the server has no UPS")
    assert embedder.mode == "local"
    assert len(first) == 384
    assert first == second
    norm = sum(value * value for value in first) ** 0.5
    assert abs(norm - 1.0) < 1e-6
    assert first != other
    embedder.close()
