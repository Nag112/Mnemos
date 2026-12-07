"""A memory is one self-contained statement, not a piece of transcript."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Tier = Literal["fact", "event", "note", "habit", "directive"]
Status = Literal["active", "superseded", "invalidated", "expired"]

LONG_TERM_TIERS = ("fact", "event", "habit")


class Memory(BaseModel):
    id: str
    bank: str
    text: str
    tier: Tier
    category: str = "general"
    subject: str = ""
    entities: list[str] = Field(default_factory=list)
    importance: int = 3
    learned_at: datetime
    occurred_at: datetime | None = None
    expires_at: datetime | None = None
    pattern: str | None = None
    status: Status = "active"
    supersedes: list[str] = Field(default_factory=list)
    superseded_by: list[str] = Field(default_factory=list)
    source: dict = Field(default_factory=dict)
    recall_count: int = 0
    last_recalled_at: datetime | None = None
    last_confirmed_at: datetime | None = None

    def payload(self) -> dict:
        data = self.model_dump(mode="json")
        return data


def memory_from_payload(payload: dict) -> Memory:
    return Memory.model_validate(payload)
