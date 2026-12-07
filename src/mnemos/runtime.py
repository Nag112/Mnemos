"""Wires the process-local services the API calls."""

from __future__ import annotations

import threading
from pathlib import Path

from mnemos.buffer import Buffer
from mnemos.config import Settings
from mnemos.embed import Embedder
from mnemos.rerank import Reranker
from mnemos.store import Store


class Runtime:
    def __init__(self, settings: Settings):
        self.settings = settings
        data = _abs(settings.data_dir)
        data.mkdir(parents=True, exist_ok=True)
        self.buffer = Buffer(data / "buffer.db")
        if settings.qdrant.url:
            self.store = Store(url=settings.qdrant.url, api_key=settings.qdrant.api_key)
        else:
            self.store = Store(path=str(_abs(settings.qdrant.path)))
        self.embedder = Embedder(settings.embed)
        self.reranker = Reranker(settings.rerank)
        self.lock = threading.RLock()
        dim = len(self.embedder.embed_one("mnemos"))
        self.store.ensure(dim)
        from mnemos.episodes import EpisodeService
        from mnemos.maintenance import MaintenanceScheduler

        self.episodes = EpisodeService(self)
        self.maintenance = MaintenanceScheduler(self)

    def close(self) -> None:
        self.episodes.stop()
        self.maintenance.stop()
        self.embedder.close()
        self.reranker.close()
        self.store.close()
        self.buffer.close()


def _abs(path: str) -> Path:
    value = Path(path)
    if not value.is_absolute():
        value = Path.cwd() / value
    return value
