"""Code checks on a candidate memory. No model call."""

from __future__ import annotations

import re
from datetime import datetime

from mnemos.scrub import contains_secret

_RELATIVE = re.compile(
    r"\b("
    r"today|tomorrow|yesterday|tonight|last week|next week|this week|"
    r"last month|next month|this morning|this evening|this afternoon|last night|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday"
    r")\b",
    re.IGNORECASE,
)
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'-]*")
_WEAK = frozenset(
    {
        "i", "me", "my", "he", "she", "it", "they", "them", "we", "you", "that",
        "this", "those", "these", "his", "her", "their", "a", "an", "the", "to",
        "for", "of", "and", "or", "is", "are", "was", "were", "be", "likes",
        "like", "prefers", "prefer", "wants", "want", "has", "had", "does", "do",
        "on", "in", "at",
    }
)


def relative_time_left(text: str) -> bool:
    return _RELATIVE.search(text) is not None


def pronoun_fragment(text: str) -> bool:
    words = _WORD.findall(text)
    if len(words) >= 6:
        return False
    return not any(word.lower() not in _WEAK for word in words)


def rejection(text: str, *, tier: str, expires_at: datetime | None, now: datetime) -> str | None:
    if contains_secret(text):
        return "secret"
    if relative_time_left(text):
        return "relative time"
    if pronoun_fragment(text):
        return "pronoun fragment"
    if tier == "note":
        if expires_at is None or expires_at <= now:
            return "note already expired"
    return None
