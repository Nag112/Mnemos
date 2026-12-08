# Mnemos

Self-hosted memory for AI Personal Assistant. Recall runs on every message. A conversation is written down once, after it settles, so each memory carries its context, its outcome, and absolute dates.

Hermes switches by pointing `memory.provider` at this service. Claude Code and other LAN agents use the MCP endpoint. Backing services (Qdrant, the embedder, the reranker, the writer model) are never called by agents directly.

The build is split into Vikunja tasks `MNEM-1` … `MNEM-25`. See [BUILD.md](BUILD.md).

## Run locally

No GPU and no Qdrant server are required. Embeddings, sparse vectors, and reranking fall back to local code when the model URLs are down, and Qdrant runs from `./data/qdrant`.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/mnemos --config config.example.yaml
```

The service listens on port **8890**.

- Health: [http://127.0.0.1:8890/health](http://127.0.0.1:8890/health)
- Review: [http://127.0.0.1:8890/review](http://127.0.0.1:8890/review)
- Metrics: [http://127.0.0.1:8890/metrics](http://127.0.0.1:8890/metrics)

Dev bearer tokens in `config.example.yaml`:

| Key | Token | Scope |
| --- | --- | --- |
| hermes | `hermes-dev-key` | agent, bank `hermes` |
| admin | `admin-dev-key` | admin, every bank |

Replace them before the port is reachable on the LAN. Keys are hashed at load; agent keys cannot hard-delete.

```bash
.venv/bin/pytest
```

## Docker

On jarvis, Qdrant and Mnemos are the new containers. The embedder (`:9099`), reranker (`:9098`), and writer (LiteLLM `:4000`) are already running; `config.docker.yaml` points at them and falls back locally when a URL is down.

```bash
docker compose up --build
```

Qdrant is bound to localhost. Mnemos is on `8890`. The volume `/data/mnemos` holds `buffer.db`.

## What an agent calls

Every call sends `Authorization: Bearer <key>`.

1. Before the model answers, `POST /v1/default/banks/hermes/context` with the current message and the last two turns. Inject `block` unchanged. An empty string means inject nothing. Time out at 800 ms and continue without memory.
2. After the turn, `POST /v1/default/banks/hermes/turns` with the user text and the final assistant text. Do not send tool output.
3. On `/new`, session close, or session reset, `POST /v1/default/banks/hermes/episodes/flush`.
4. Skip both for cron jobs, subagents, and system flushes.

`examples/hermes_provider.py` is that hook and nothing else. Rolling back is `memory.provider: elephant`.

Hindsight retain still works: `POST /memories` with `items: [{content, context, tags, timestamp}]` goes through the writer, so the stored memory is not the raw line.

MCP is at `POST /mcp` (agent tools) and `POST /mcp/admin` (a separate admin key). Agent tools include `memory_context`, `memory_search`, `memory_reflect`, `memory_save`, `memory_correct`, `memory_forget`, `turn_report`, and `session_end`. Hard delete is only on the admin endpoint.

## Banks

`config.example.yaml` defines the hermes bank: user name Charan, timezone `Asia/Kolkata`, day ends at 04:00. Notes expire at that boundary. The injection block dates long-term memories by when they were learned and tells the model that clock times inside them are history.
