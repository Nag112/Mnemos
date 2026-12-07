"""REST paths shaped like Hindsight, plus turns, context, and per-memory edits."""

from __future__ import annotations

from datetime import datetime
from uuid import uuid4
from zoneinfo import ZoneInfo

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from mnemos.recall import run_recall
from mnemos.reflect import reflect
from mnemos.records import Memory
from mnemos.scrub import scrub
from mnemos.sparse import sparse_vector
from mnemos.store import list_filter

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


class ReflectIn(BaseModel):
    question: str
    now: datetime | None = None


@router.post("/reflect")
def reflect_route(bank: str, body: ReflectIn, request: Request) -> dict:
    settings = _require_bank(request, bank)
    runtime = request.app.state.runtime
    return reflect(runtime, bank, body.question, _now(settings, bank, body.now))


class PatchIn(BaseModel):
    text: str | None = None
    tier: str | None = None
    category: str | None = None
    subject: str | None = None
    importance: int | None = None
    status: str | None = None


class DirectivesIn(BaseModel):
    items: list[str]


class BankPatch(BaseModel):
    user_name: str | None = None
    timezone: str | None = None
    day_ends_at_hour: int | None = None
    missions: list[str] | None = None


def _dump(memory: Memory) -> dict:
    return memory.model_dump(mode="json")


def _chain(store, memory: Memory) -> list[dict]:
    seen: dict[str, Memory] = {}

    def walk(memory_id: str) -> None:
        if memory_id in seen:
            return
        item = store.get_memory(memory_id)
        if item is None:
            return
        seen[memory_id] = item
        for link in [*item.supersedes, *item.superseded_by]:
            walk(link)

    walk(memory.id)
    ordered = sorted(seen.values(), key=lambda item: item.learned_at)
    return [_dump(item) for item in ordered]


def _require_admin(request: Request) -> None:
    if not request.state.principal.is_admin:
        raise HTTPException(status_code=403, detail="admin scope required")


@router.get("/memories")
def list_memories(
    bank: str,
    request: Request,
    tier: str | None = None,
    status: str | None = None,
    category: str | None = None,
    subject: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
) -> dict:
    _require_bank(request, bank)
    memories = request.app.state.runtime.store.scroll(
        list_filter(bank, tier=tier, status=status, category=category, subject=subject),
        limit=500,
    )
    if since or until:
        kept = []
        for memory in memories:
            if since and memory.learned_at < since:
                continue
            if until and memory.learned_at > until:
                continue
            kept.append(memory)
        memories = kept
    return {"memories": [_dump(memory) for memory in memories]}


@router.get("/memories/{memory_id}")
def get_memory(bank: str, memory_id: str, request: Request) -> dict:
    _require_bank(request, bank)
    memory = request.app.state.runtime.store.get_memory(memory_id)
    if memory is None or memory.bank != bank:
        raise HTTPException(status_code=404, detail="unknown memory")
    return {"memory": _dump(memory), "chain": _chain(request.app.state.runtime.store, memory)}


@router.patch("/memories/{memory_id}")
def patch_memory(bank: str, memory_id: str, body: PatchIn, request: Request) -> dict:
    _require_bank(request, bank)
    runtime = request.app.state.runtime
    fields = body.model_dump(exclude_none=True)
    if not fields:
        raise HTTPException(status_code=400, detail="no fields")
    updated = runtime.store.patch_memory(memory_id, fields)
    if updated is None or updated.bank != bank:
        raise HTTPException(status_code=404, detail="unknown memory")
    if "text" in fields:
        dense = runtime.embedder.embed_one(updated.text)
        indices, values = sparse_vector(updated.text)
        runtime.store.upsert_memory(updated, dense, indices, values)
    return {"memory": _dump(updated)}


@router.delete("/memories/{memory_id}")
def delete_memory(bank: str, memory_id: str, request: Request) -> dict:
    _require_bank(request, bank)
    _require_admin(request)
    runtime = request.app.state.runtime
    memory = runtime.store.get_memory(memory_id)
    if memory is None or memory.bank != bank:
        raise HTTPException(status_code=404, detail="unknown memory")
    runtime.store.delete_memory(memory_id)
    return {"deleted": memory_id}


@router.get("/directives")
def get_directives(bank: str, request: Request) -> dict:
    _require_bank(request, bank)
    rows = request.app.state.runtime.store.scroll(
        list_filter(bank, tier="directive", status="active"),
        limit=100,
    )
    return {"directives": [{"id": row.id, "text": row.text} for row in rows]}


@router.put("/directives")
def put_directives(bank: str, body: DirectivesIn, request: Request) -> dict:
    _require_bank(request, bank)
    _require_admin(request)
    runtime = request.app.state.runtime
    current = runtime.store.scroll(list_filter(bank, tier="directive", status="active"), limit=100)
    wanted = [item.strip() for item in body.items if item.strip()]
    for memory in current:
        if memory.text not in wanted:
            runtime.store.patch_memory(memory.id, {"status": "invalidated"})
    existing = {memory.text for memory in current}
    now = _now(runtime.settings, bank, None)
    for text in wanted:
        if text in existing:
            continue
        memory = Memory(
            id=str(uuid4()),
            bank=bank,
            text=text,
            tier="directive",
            category="rule",
            subject="standing instruction",
            importance=5,
            learned_at=now,
            source={"agent": request.state.principal.name},
        )
        runtime.store.upsert_memory(memory, runtime.embedder.embed_one(text), *sparse_vector(text))
    rows = runtime.store.scroll(list_filter(bank, tier="directive", status="active"), limit=100)
    return {"directives": [{"id": row.id, "text": row.text} for row in rows]}


@router.get("")
def get_bank(bank: str, request: Request) -> dict:
    settings = _require_bank(request, bank)
    profile = settings.bank(bank)
    return {
        "bank": bank,
        "user_name": profile.user_name,
        "timezone": profile.timezone,
        "day_ends_at_hour": profile.day_ends_at_hour,
        "missions": profile.missions,
        "recall": settings.recall.model_dump(),
    }


@router.patch("")
def patch_bank(bank: str, body: BankPatch, request: Request) -> dict:
    settings = _require_bank(request, bank)
    profile = settings.banks[bank]
    updates = body.model_dump(exclude_none=True)
    settings.banks[bank] = profile.model_copy(update=updates)
    return get_bank(bank, request)


@router.get("/export")
def export_bank(bank: str, request: Request) -> dict:
    _require_bank(request, bank)
    memories = request.app.state.runtime.store.scroll(list_filter(bank), limit=5000)
    return {
        "bank": bank,
        "memories": [
            {
                "text": memory.text,
                "payload": _dump(memory),
                "supersedes": memory.supersedes,
                "superseded_by": memory.superseded_by,
            }
            for memory in memories
        ],
    }
