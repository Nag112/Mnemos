"""Tokenizing shared by the local embedder, BM25, and the reranker."""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*", re.IGNORECASE)

STOPWORDS = frozenset(
    {
        "a", "an", "the", "to", "for", "of", "and", "or", "i", "me", "my",
        "what", "should", "how", "is", "are", "do", "does", "on", "in", "it",
        "that", "this", "we", "you", "with", "from", "at", "be", "was", "were",
    }
)


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in _TOKEN.finditer(text)]
