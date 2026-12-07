"""Dense embeddings. OpenAI-style HTTP, then a deterministic local fallback."""

from __future__ import annotations

import hashlib
import math
import time

import httpx

from mnemos.config import EmbedConfig
from mnemos.text import tokenize


def _unit(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in values)) or 1.0
    return [value / norm for value in values]


def hash_embed(text: str, dim: int) -> list[float]:
    vector = [0.0] * dim
    tokens = tokenize(text) or ["empty"]
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign * (1.0 + (digest[5] / 255))
    return _unit(vector)


class Embedder:
    def __init__(self, config: EmbedConfig):
        self.config = config
        self.mode = "local"
        self.dim = config.local_dim
        self._local_until = 0.0
        self._http = httpx.Client(timeout=config.timeout_s)

    def close(self) -> None:
        self._http.close()

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self.config.local_fallback and time.time() < self._local_until:
            self.mode = "local"
            return [hash_embed(text, self.dim) for text in texts]
        try:
            response = self._http.post(
                self.config.url.rstrip("/") + "/embeddings",
                json={"model": self.config.model, "input": texts},
            )
            response.raise_for_status()
            rows = sorted(response.json()["data"], key=lambda row: row.get("index", 0))
            vectors = [list(row["embedding"]) for row in rows]
            if not vectors or len(vectors) != len(texts):
                raise ValueError("embedding response did not match the input")
            self.mode = "http"
            self.dim = len(vectors[0])
            return vectors
        except Exception:
            if not self.config.local_fallback:
                raise
            self.mode = "local"
            self.dim = self.config.local_dim
            self._local_until = time.time() + 30
            return [hash_embed(text, self.dim) for text in texts]

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]
