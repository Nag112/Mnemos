"""MCP over Streamable HTTP. Agent tools and admin tools are different servers."""

from __future__ import annotations

import json
from datetime import datetime
from uuid import uuid4

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from mnemos.extract import Candidate
from mnemos.records import Memory
from mnemos.reflect import reflect
from mnemos.scrub import scrub
from mnemos.sparse import sparse_vector
from mnemos.store import list_filter

PROTOCOL = "2025-03-26"
router = APIRouter()

_AGENT_TOOLS = [
    ("memory_context", "Injection block for the current message.", {"query": "string", "recent": "array", "max_tokens": "integer", "bank": "string"}, ["query"]),
    ("memory_search", "Ranked memories with ids and dates.", {"query": "string", "tiers": "array", "limit": "integer", "bank": "string"}, ["query"]),
    ("memory_reflect", "Answer from memories, citing ids.", {"question": "string", "bank": "string"}, ["question"]),
    ("memory_save", "Keep something, via the writer.", {"content": "string", "why": "string", "bank": "string"}, ["content"]),
    ("memory_correct", "Supersede a memory with a correction.", {"id": "string", "query": "string", "correction": "string", "bank": "string"}, ["correction"]),
    ("memory_forget", "Invalidate a memory. Reversible.", {"id": "string", "reason": "string", "bank": "string"}, ["id"]),
    ("turn_report", "Buffer one completed turn.", {"session_id": "string", "user": "string", "assistant": "string", "bank": "string"}, ["session_id", "user", "assistant"]),
    ("session_end", "Flush the session's open episode.", {"session_id": "string", "bank": "string"}, ["session_id"]),
]
_ADMIN_TOOLS = [
    ("memory_delete", "Hard-delete one memory.", {"id": "string", "bank": "string"}, ["id"]),
    ("memory_list", "List memories.", {"tier": "string", "status": "string", "bank": "string"}, []),
    ("bank_export", "Export the bank as JSON.", {"bank": "string"}, []),
    ("bank_config", "Read or patch bank config.", {"user_name": "string", "bank": "string"}, []),
    ("directive_set", "Replace standing instructions.", {"items": "array", "bank": "string"}, ["items"]),
    ("review_queue", "Memories flagged for review.", {"bank": "string"}, []),
]


def _schema(fields: dict[str, str], required: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {name: {"type": kind} for name, kind in fields.items()},
        "required": required,
    }


def _tools(admin: bool) -> list[dict]:
    catalog = _ADMIN_TOOLS if admin else _AGENT_TOOLS
    return [
        {"name": name, "description": description, "inputSchema": _schema(fields, required)}
        for name, description, fields, required in catalog
    ]


def _ok(ident, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": ident, "result": result}


def _err(ident, message: str, code: int = -32600) -> dict:
    return {"jsonrpc": "2.0", "id": ident, "error": {"code": code, "message": message}}


def _bank(request: Request, args: dict) -> str:
    principal = request.state.principal
    settings = request.app.state.settings
    bank = args.get("bank")
    if not bank:
        named = [item for item in principal.banks if item != "*"]
        bank = named[0] if len(named) == 1 else "hermes"
    if bank not in settings.banks:
        raise ValueError(f"unknown bank {bank}")
    if not principal.allows(bank):
        raise PermissionError("key is not bound to this bank")
    return bank


def _text(payload) -> dict:
    if not isinstance(payload, str):
        payload = json.dumps(payload, default=str)
    return {"content": [{"type": "text", "text": payload}], "isError": False}


def handle(request: Request, message: dict, *, admin: bool) -> dict | None:
    method = message.get("method", "")
    if method.startswith("notifications/"):
        return None
    ident = message.get("id")
    params = message.get("params") or {}
    if method == "initialize":
        return _ok(
            ident,
            {
                "protocolVersion": PROTOCOL,
                "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
                "serverInfo": {"name": "mnemos-admin" if admin else "mnemos", "version": "0.1.0"},
            },
        )
    if method == "ping":
        return _ok(ident, {})
    if method == "tools/list":
        return _ok(ident, {"tools": _tools(admin)})
    if method == "tools/call":
        name = params.get("name")
        allowed = {tool["name"] for tool in _tools(admin)}
        if name not in allowed:
            return _ok(ident, {"content": [{"type": "text", "text": "tool is not on this endpoint"}], "isError": True})
        try:
            payload = _call(request, name, params.get("arguments") or {})
        except Exception as exc:
            return _ok(ident, {"content": [{"type": "text", "text": str(exc)}], "isError": True})
        return _ok(ident, _text(payload))
    if method == "resources/list":
        return _ok(ident, {"resources": _resources(request)})
    if method == "resources/read":
        return _ok(ident, _read_resource(request, params.get("uri", "")))
    if method == "prompts/list":
        return _ok(
            ident,
            {
                "prompts": [
                    {
                        "name": "with-memory",
                        "description": "Ask a question with the memory block already wrapped around it.",
                        "arguments": [
                            {"name": "question", "required": True},
                            {"name": "bank", "required": False},
                        ],
                    }
                ]
            },
        )
    if method == "prompts/get":
        args = params.get("arguments") or {}
        bank = _bank(request, args)
        question = args.get("question", "")
        block = _call(request, "memory_context", {"query": question, "bank": bank})["block"]
        return _ok(
            ident,
            {
                "description": "Question wrapped with the memory block.",
                "messages": [
                    {"role": "user", "content": {"type": "text", "text": f"{block}\n\n{question}".strip()}}
                ],
            },
        )
    return _err(ident, f"unknown method {method}", code=-32601)


def _resources(request: Request) -> list[dict]:
    principal = request.state.principal
    banks = list(request.app.state.settings.banks) if "*" in principal.banks else list(principal.banks)
    rows = []
    for bank in banks:
        rows.append({"uri": f"memory://{bank}/today", "name": f"{bank} today", "mimeType": "text/plain"})
        rows.append({"uri": f"memory://{bank}/directives", "name": f"{bank} directives", "mimeType": "text/plain"})
    return rows


def _read_resource(request: Request, uri: str) -> dict:
    prefix = "memory://"
    if not uri.startswith(prefix) or uri.count("/") < 3:
        raise ValueError("resource uri must look like memory://bank/today")
    _scheme, bank, kind = uri.split("/", 2)[0], uri[len(prefix):].split("/", 1)[0], uri.rsplit("/", 1)[-1]
    _bank(request, {"bank": bank})
    runtime = request.app.state.runtime
    if kind == "today":
        notes = runtime.store.scroll(list_filter(bank, tier="note", status="active"), limit=50)
        body = "\n".join(f"- {note.text}" for note in notes) or ""
    elif kind == "directives":
        rows = runtime.store.scroll(list_filter(bank, tier="directive", status="active"), limit=50)
        body = "\n".join(f"- {row.text}" for row in rows) or ""
    else:
        raise ValueError("unknown resource")
    return {"contents": [{"uri": uri, "mimeType": "text/plain", "text": body}]}


def _call(request: Request, name: str, args: dict):
    from mnemos.api import _now
    from mnemos.consolidate import keep
    from mnemos.recall import run_recall

    runtime = request.app.state.runtime
    bank = _bank(request, args)
    now = _now(runtime.settings, bank, None)
    if name == "memory_context":
        result = run_recall(
            settings=runtime.settings,
            store=runtime.store,
            embedder=runtime.embedder,
            reranker=runtime.reranker,
            bank=bank,
            query=args["query"],
            recent=args.get("recent") or [],
            now=now,
            max_tokens=args.get("max_tokens"),
            inject=True,
        )
        return {"block": result.block}
    if name == "memory_search":
        result = run_recall(
            settings=runtime.settings,
            store=runtime.store,
            embedder=runtime.embedder,
            reranker=runtime.reranker,
            bank=bank,
            query=args["query"],
            recent=[],
            now=now,
            tiers=args.get("tiers"),
            limit=args.get("limit") or 10,
            inject=False,
            max_tokens=4000,
        )
        return [
            {"id": item.memory.id, "text": item.memory.text, "tier": item.memory.tier, "learned_at": item.memory.learned_at.date().isoformat(), "score": round(item.score, 4)}
            for item in result.memories
        ]
    if name == "memory_reflect":
        return reflect(runtime, bank, args["question"], now)
    if name == "memory_save":
        return _save(request, bank, args["content"], now)
    if name == "memory_correct":
        return _correct(request, bank, args, now)
    if name == "memory_forget":
        memory = runtime.store.get_memory(args["id"])
        if memory is None or memory.bank != bank:
            raise ValueError("unknown memory")
        runtime.store.patch_memory(memory.id, {"status": "invalidated"})
        return {"id": memory.id, "status": "invalidated", "reason": args.get("reason")}
    if name == "turn_report":
        turn = runtime.buffer.append_turn(
            bank=bank,
            session_id=args["session_id"],
            agent=request.state.principal.name,
            at=now.isoformat(),
            user_text=scrub(args["user"]),
            assistant_text=scrub(args.get("assistant") or ""),
        )
        runtime.episodes.after_append(turn)
        return {"turn_id": turn.id}
    if name == "session_end":
        runtime.episodes.flush(bank, args["session_id"])
        runtime.episodes.drain()
        return {"status": "flushed"}
    if name == "memory_delete":
        runtime.store.delete_memory(args["id"])
        return {"deleted": args["id"]}
    if name == "memory_list":
        rows = runtime.store.scroll(
            list_filter(bank, tier=args.get("tier"), status=args.get("status")),
            limit=100,
        )
        return [{"id": row.id, "text": row.text, "tier": row.tier, "status": row.status} for row in rows]
    if name == "bank_export":
        rows = runtime.store.scroll(list_filter(bank), limit=5000)
        return {"bank": bank, "memories": [row.model_dump(mode="json") for row in rows]}
    if name == "bank_config":
        profile = runtime.settings.banks[bank]
        if args.get("user_name"):
            runtime.settings.banks[bank] = profile.model_copy(update={"user_name": args["user_name"]})
            profile = runtime.settings.banks[bank]
        return {"user_name": profile.user_name, "timezone": profile.timezone}
    if name == "directive_set":
        items = args.get("items") or []
        current = runtime.store.scroll(list_filter(bank, tier="directive", status="active"), limit=100)
        for memory in current:
            if memory.text not in items:
                runtime.store.patch_memory(memory.id, {"status": "invalidated"})
        for text in items:
            if any(memory.text == text for memory in current):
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
        return {"count": len(items)}
    if name == "review_queue":
        return runtime.buffer.flags(bank)
    raise ValueError(f"unknown tool {name}")


def _save(request: Request, bank: str, content: str, now: datetime) -> dict:
    runtime = request.app.state.runtime
    turn = runtime.buffer.append_turn(
        bank=bank,
        session_id=f"save-{uuid4().hex[:8]}",
        agent=request.state.principal.name,
        at=now.isoformat(),
        user_text=scrub(content),
        assistant_text="",
    )
    runtime.episodes.flush(bank, turn.session_id)
    runtime.episodes.drain()
    episode = next(
        (
            item
            for item in runtime.store.scroll_episodes(bank)
            if turn.id in item.get("turn_ids", [])
        ),
        None,
    )
    if episode is None or not episode.get("memory_ids"):
        return {"stored": [], "why": "nothing worth keeping"}
    memories = [runtime.store.get_memory(memory_id) for memory_id in episode["memory_ids"]]
    return {"stored": [{"id": memory.id, "text": memory.text} for memory in memories if memory]}


def _correct(request: Request, bank: str, args: dict, now: datetime) -> dict:
    from mnemos.consolidate import keep

    runtime = request.app.state.runtime
    memory = None
    if args.get("id"):
        memory = runtime.store.get_memory(args["id"])
    elif args.get("query"):
        from mnemos.recall import run_recall

        found = run_recall(
            settings=runtime.settings,
            store=runtime.store,
            embedder=runtime.embedder,
            reranker=runtime.reranker,
            bank=bank,
            query=args["query"],
            recent=[],
            now=now,
            limit=1,
            inject=False,
            max_tokens=400,
        )
        if found.memories:
            memory = found.memories[0].memory
    if memory is None:
        raise ValueError("no memory matched")
    candidate = Candidate(
        text=args["correction"],
        tier=memory.tier,
        subject=memory.subject,
        entities=memory.entities,
        importance=memory.importance,
        category=memory.category,
    )

    class _Job:
        bank = memory.bank
        episode_id = "correction"
        turn_ids: list[int] = []

    new_id = keep(runtime, _Job(), candidate, now)
    if new_id is None:
        updated = runtime.store.get_memory(memory.id)
        return {"id": memory.id, "status": updated.status if updated else "missing"}
    return {"id": new_id, "supersedes": [memory.id]}


@router.post("/mcp")
@router.post("/mcp/admin")
async def mcp_endpoint(request: Request):
    admin = request.url.path.rstrip("/").endswith("/admin")
    try:
        message = await request.json()
    except Exception:
        return JSONResponse(_err(None, "invalid json"), status_code=400)
    if isinstance(message, list):
        replies = [reply for item in message if (reply := handle(request, item, admin=admin)) is not None]
        return JSONResponse(replies)
    reply = handle(request, message, admin=admin)
    if reply is None:
        return Response(status_code=202)
    return JSONResponse(reply)
