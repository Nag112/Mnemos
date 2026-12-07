"""REST paths shaped like Hindsight, plus turns, context, and per-memory edits."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from mnemos.recall import run_recall
from mnemos.scrub import scrub

router = APIRouter(prefix="/v1/default/banks/{bank}")


class TurnIn(BaseModel):
    session_id: str
    agent: str = ""
    at: datetime
    user: str
    assistant: str = ""


class ContextIn(BaseModel):
    query: str
    recent: list[str] = Field(default_factory=list)
    max_tokens: int | None = None
    now: datetime | None = None


class RecallIn(BaseModel):
    query: str
    types: list[str] | None = None
    limit: int = 10
    include_superseded: bool = False
    now: datetime | None = None


def _require_bank(request: Request, bank: str):
    settings = request.app.state.settings
    if bank not in settings.banks:
        raise HTTPException(status_code=404, detail="unknown bank")
    return settings


def _now(settings, bank: str, given: datetime | None) -> datetime:
    zone = ZoneInfo(settings.bank(bank).timezone)
    if given is None:
        return datetime.now(zone)
    if given.tzinfo is None:
        return given.replace(tzinfo=zone)
    return given


def _public_memory(item) -> dict:
    memory = item.memory
    learned = memory.learned_at
    return {
        "id": memory.id,
        "text": memory.text,
        "tier": memory.tier,
        "subject": memory.subject,
        "learned_at": learned.date().isoformat() if learned else None,
        "occurred_at": memory.occurred_at.isoformat() if memory.occurred_at else None,
        "score": round(item.score, 4),
    }


@router.post("/turns", status_code=202)
def append_turn(bank: str, body: TurnIn, request: Request) -> dict:
    _require_bank(request, bank)
    runtime = request.app.state.runtime
    principal = request.state.principal
    turn = runtime.buffer.append_turn(
        bank=bank,
        session_id=body.session_id,
        agent=principal.name,
        at=body.at.isoformat(),
        user_text=scrub(body.user),
        assistant_text=scrub(body.assistant),
    )
    runtime.episodes.after_append(turn)
    open_turns = len(runtime.buffer.open_turns(bank, body.session_id))
    return {"turn_id": turn.id, "open_turns": open_turns}


class FlushIn(BaseModel):
    session_id: str | None = None


@router.post("/episodes/flush")
def flush_episodes(bank: str, request: Request, body: FlushIn | None = None) -> dict:
    _require_bank(request, bank)
    runtime = request.app.state.runtime
    session_id = body.session_id if body else None
    runtime.episodes.flush(bank, session_id)
    runtime.episodes.drain()
    return {"status": "flushed", "session_id": session_id}


@router.post("/context")
def context(bank: str, body: ContextIn, request: Request) -> dict:
    settings = _require_bank(request, bank)
    runtime = request.app.state.runtime
    now = _now(settings, bank, body.now)
    result = run_recall(
        settings=settings,
        store=runtime.store,
        embedder=runtime.embedder,
        reranker=runtime.reranker,
        bank=bank,
        query=body.query,
        recent=body.recent,
        now=now,
        max_tokens=body.max_tokens,
        inject=True,
    )
    ids = [item.memory.id for item in result.memories]
    runtime.buffer.log_injection(bank, body.query, ids, result.latency_ms)
    for item in result.memories:
        memory = item.memory
        runtime.store.patch_memory(
            memory.id,
            {
                "recall_count": memory.recall_count + 1,
                "last_recalled_at": now,
            },
        )
    return {
        "block": result.block,
        "memories": [_public_memory(item) for item in result.memories],
        "latency_ms": result.latency_ms,
    }


@router.post("/memories/recall")
def memories_recall(bank: str, body: RecallIn, request: Request) -> dict:
    settings = _require_bank(request, bank)
    runtime = request.app.state.runtime
    now = _now(settings, bank, body.now)
    result = run_recall(
        settings=settings,
        store=runtime.store,
        embedder=runtime.embedder,
        reranker=runtime.reranker,
        bank=bank,
        query=body.query,
        recent=[],
        now=now,
        tiers=body.types,
        limit=body.limit,
        include_superseded=body.include_superseded,
        inject=False,
        max_tokens=10_000,
    )
    return {"results": [_public_memory(item) for item in result.memories]}
