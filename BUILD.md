# Mnemos build plan

Mnemos is a self-hosted memory service for Charan's agents. Hermes switches by changing `memory.provider` and the base URL. This plan splits the spec into Vikunja tasks in project **MNEM** (one commit per task, subject prefixed with the task identifier). Each phase is usable on its own. Do not start the next phase until its gate holds.

Vikunja: project `MNEM`, tasks `MNEM-1` … `MNEM-25`.

## Phase 1 — Store and recall

Gate: migrated facts answer the recall set at ≥ 85% hit rate, and `/context` p95 stays ≤ 500 ms. Offline stand-in: the recall fixture in tests, with the local embedder and reranker.

| Task | Commit subject | Done when |
| --- | --- | --- |
| MNEM-1 | Record the build plan and phase gates | This plan lists every task and the gate it sits under |
| MNEM-2 | Scaffold the FastAPI service and configuration | Process boots and `GET /health` is ok with no GPU and no Qdrant server |
| MNEM-3 | Add bearer auth bound to banks and scopes | Missing key is 401; wrong bank is 403; agent and admin scopes differ |
| MNEM-4 | Add the SQLite episode buffer | Two workers cannot claim the same turns; the db survives a restart |
| MNEM-5 | Create the memory schema and Qdrant collections | A fact upserts and reads back with its payload |
| MNEM-6 | Add the dense embedder with a local fallback | `embed()` returns a stable unit vector when the model URL is down |
| MNEM-7 | Add sparse BM25 vectors | A rare token outranks a dense-only near miss |
| MNEM-8 | Add hybrid search with reciprocal rank fusion | Expired notes drop out; directives are always fetched |
| MNEM-9 | Add the reranker with a local fallback | A relevant memory outranks an unrelated one without TEI |
| MNEM-10 | Score, budget, and format the injection block | Old clock times are not "today"; small talk returns `""` |
| MNEM-11 | Serve `/context` and `/memories/recall` | Response matches the spec shape, including `latency_ms` |

## Phase 2 — Episode writer

Gate: ≥ 90% precision on the hand-reviewed episodes. Offline stand-in: the balaclava preference and a dated trip come out self-contained, in third person, with absolute dates, and assistant text is not stored as fact.

| Task | Commit subject | Done when |
| --- | --- | --- |
| MNEM-12 | Scrub secrets and validate writer candidates | A JWT never reaches the buffer; leftover "tomorrow" is rejected |
| MNEM-13 | Accept turns into the episode buffer | `POST /turns` returns 202 with `turn_id` and `open_turns` |
| MNEM-14 | Close episodes on settle triggers and flush | Flush closes the episode; a full window carries 4 context turns forward |
| MNEM-15 | Extract and store memories from an episode | One fact and one dated event are stored from a two-turn episode |

## Phase 3 — Consolidation and habits

Gate: duplicate rate ≤ 2% after the Hindsight import. Offline stand-in: repeat skips, contradiction supersedes, "no longer true" invalidates, five swipe-in days become one habit.

| Task | Commit subject | Done when |
| --- | --- | --- |
| MNEM-16 | Consolidate with add, skip, merge, supersede, and invalidate | Version links are written; negations are not memories of their own |
| MNEM-17 | Add memory CRUD, directives, bank config, and export | Agent hard-delete is forbidden; JSON export can rebuild the bank |
| MNEM-18 | Learn habits from pattern samples | Five distinct days yield one habit; the days stay out of long-term recall |
| MNEM-19 | Run nightly maintenance | Expired notes leave recall; 30-day-old expired notes are deleted; low-value never-recalled memories are flagged, not deleted |

## Phase 4 — MCP, reflect, and the review page

Gate: zero stale-time errors, and shadow-mode recall is no worse than the elephant plugin. Offline stand-in: the injection block's "Now" line and the tests in MNEM-10, plus agent vs admin MCP scope.

| Task | Commit subject | Done when |
| --- | --- | --- |
| MNEM-20 | Answer `/reflect` with citations | The answer cites memory ids and adds nothing beyond them |
| MNEM-21 | Expose Prometheus metrics | A recall shows up in the latency histogram |
| MNEM-22 | Serve agent and admin MCP tools | `/mcp` cannot hard-delete; `/mcp/admin` can |
| MNEM-23 | Accept Hindsight retain bodies and import | Retain runs through the writer; raw transcript text is not the stored memory |
| MNEM-24 | Add the small review page | Filter, inspect the version chain, invalidate |

## Phase 5 — Package and cutover

Gate: Hermes `memory.provider` can point at Mnemos; Hindsight stays stopped for 30 days before deletion. The fine-tuned small writer is a later model swap, not a code fork: `models.writer` changes in config.

| Task | Commit subject | Done when |
| --- | --- | --- |
| MNEM-25 | Package Docker, tests, and the runbook | `pytest` passes with no LAN models; README covers run, auth, and the Hermes hook |

## Out of this build

Multi-tenant SaaS, billing, document RAG, and replacing the agent's context window. The Hermes plugin file itself stays in the Hermes repo; this repo documents the hook contract and ships the service the hook calls.

## Cutover, after the gates

1. Import the 99 world facts and 2 experience facts through consolidation. Do not import observations.
2. Re-write the balaclava and hair-oil episodes from the original sessions and supersede the context-free lines.
3. Shadow mode for one week: Hermes still reads from elephant; Mnemos receives the same turns.
4. Switch `memory.provider` to `mnemos`. Keep Hindsight stopped, not deleted, for 30 days.
5. Point `models.writer.model` at the fine-tuned small model only after it matches the teacher on the labelled set.
