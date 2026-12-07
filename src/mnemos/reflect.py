"""Answer a question from retrieved memories only. Never called on the fast path."""

from __future__ import annotations

import os
from datetime import datetime

import httpx

from mnemos.recall import run_recall


def reflect(runtime, bank: str, question: str, now: datetime) -> dict:
    result = run_recall(
        settings=runtime.settings,
        store=runtime.store,
        embedder=runtime.embedder,
        reranker=runtime.reranker,
        bank=bank,
        query=question,
        recent=[],
        now=now,
        limit=8,
        max_tokens=2000,
        inject=False,
    )
    memories = [item.memory for item in result.memories]
    if not memories:
        return {
            "answer": "I don't have a memory that answers that.",
            "memories": [],
        }
    answer = _grounded(runtime, question, memories)
    if answer is None:
        answer = " ".join(f"{memory.text} [{memory.id}]" for memory in memories)
    return {
        "answer": answer,
        "memories": [
            {"id": memory.id, "text": memory.text, "tier": memory.tier}
            for memory in memories
        ],
    }


def _grounded(runtime, question: str, memories) -> str | None:
    config = runtime.settings.writer
    if not config.url:
        return None
    sources = "\n".join(f"[{memory.id}] {memory.text}" for memory in memories)
    prompt = (
        "Answer the question using only the memories below. "
        "Cite memory ids in brackets. If they do not answer it, say so. "
        "Do not add facts that are not in the memories.\n\n"
        f"Memories:\n{sources}\n\nQuestion: {question}"
    )
    key = os.environ.get(config.key_env, "")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        response = httpx.post(
            config.url.rstrip("/") + "/chat/completions",
            headers=headers,
            json={
                "model": config.model,
                "temperature": 0,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=min(config.timeout_s, 8),
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        return None
