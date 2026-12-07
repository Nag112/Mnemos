"""In-process BM25-style sparse vectors for exact tokens (part numbers, model names)."""

from __future__ import annotations

import hashlib
import math
from collections import Counter

from mnemos.text import tokenize


def _index(token: str) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def sparse_vector(text: str) -> tuple[list[int], list[float]]:
    counts = Counter(tokenize(text))
    merged: dict[int, float] = {}
    for token, count in counts.items():
        index = _index(token)
        merged[index] = merged.get(index, 0.0) + 1.0 + math.log(count)
    return list(merged), list(merged.values())


def sparse_dot(left: str, right: str) -> float:
    l_idx, l_val = sparse_vector(left)
    r_idx, r_val = sparse_vector(right)
    weights = dict(zip(l_idx, l_val, strict=True))
    return sum(weights.get(index, 0.0) * value for index, value in zip(r_idx, r_val, strict=True))
