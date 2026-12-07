"""Shared offline settings. No GPU, no Qdrant server, no writer model."""

from pathlib import Path

from mnemos.config import EmbedConfig, KeyConfig, QdrantConfig, RerankConfig, Settings, WriterConfig


def offline_settings(tmp_path: Path, **updates) -> Settings:
    settings = Settings(
        data_dir=str(tmp_path / "data"),
        qdrant=QdrantConfig(path=str(tmp_path / "qdrant")),
        embed=EmbedConfig(url="http://127.0.0.1:9/v1", timeout_s=0.2),
        rerank=RerankConfig(url="http://127.0.0.1:9", timeout_s=0.2),
        writer=WriterConfig(url="http://127.0.0.1:9/v1", timeout_s=0.2, local_fallback=True),
        keys=[
            KeyConfig(name="hermes", token="hermes-dev-key", banks=["hermes"], scope="agent"),
            KeyConfig(name="admin", token="admin-dev-key", banks=["*"], scope="admin"),
        ],
    )
    return settings.model_copy(update=updates)
