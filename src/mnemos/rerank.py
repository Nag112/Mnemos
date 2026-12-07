"""Cross-encoder rerank via TEI, with a lexical fallback when the container is down."""

from __future__ import annotations

import time

import httpx

from mnemos.config import RerankConfig
from mnemos.records import Memory
from mnemos.text import STOPWORDS, tokenize


def _token_hit(token: str, present: set[str]) -> bool:
    if token in present:
        return True
    if len(token) < 4:
        return False
    return any(
        len(other) >= 4 and (other.startswith(token) or token.startswith(other))
        for other in present
    )


def _coverage(query: str, text: str) -> float:
    tokens = tokenize(query)
    content = [token for token in tokens if token not in STOPWORDS] or tokens
    if not content:
        return 0.0
    present = set(tokenize(text))
    hits = sum(1 for token in content if _token_hit(token, present))
    return hits / len(content)


def lexical_score(query: str, text: str) -> float:
    # A cross-encoder still fires when one of the recent turns is on the subject.
    # Score each line and keep the strongest, so context does not dilute the hit.
    lines = [line.strip() for line in query.splitlines() if line.strip()] or [query]
    return max(_coverage(line, text) for line in lines)


class Reranker:
    def __init__(self, config: RerankConfig):
        self.config = config
        self.mode = "local"
        self._local_until = 0.0
        self._http = httpx.Client(timeout=config.timeout_s)

    def close(self) -> None:
        self._http.close()

    def score(self, query: str, memories: list[Memory]) -> list[tuple[Memory, float]]:
        if not memories:
            return []
        remote = self._remote_scores(query, [memory.text for memory in memories])
        if remote is None:
            remote = [lexical_score(query, memory.text) for memory in memories]
            self.mode = "local"
        else:
            self.mode = "http"
        paired = list(zip(memories, remote, strict=True))
        paired.sort(key=lambda item: item[1], reverse=True)
        return paired

    def _remote_scores(self, query: str, texts: list[str]) -> list[float] | None:
        if time.time() < self._local_until:
            return None
        try:
            response = self._http.post(
                self.config.url.rstrip("/") + "/rerank",
                json={"model": self.config.model, "query": query, "texts": texts, "truncate": True},
            )
            response.raise_for_status()
            body = response.json()
            rows = body.get("results", body) if isinstance(body, dict) else body
            scores = [0.0] * len(texts)
            for row in rows:
                scores[int(row["index"])] = float(row["score"])
            return scores
        except Exception:
            if not self.config.local_fallback:
                raise
            self._local_until = time.time() + 30
            return None
