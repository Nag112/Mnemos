# Mnemos

Self-hosted memory for Charan's agents. Recall runs on every message. A conversation is written down once, after it settles.

This tree is the service (FastAPI on port 8890). Qdrant, the embedder, and the reranker are backing services. Agents never call them directly.

## Run locally

No GPU and no Qdrant server are required. Embeddings, sparse vectors, and reranking fall back to local implementations when the model URLs are down, and Qdrant runs from `./data/qdrant`.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/mnemos --config config.example.yaml
```

`GET /health` returns `{"status": "ok"}`.

Dev bearer tokens live in `config.example.yaml` (`hermes-dev-key`, `admin-dev-key`). Replace them before the port is reachable on the LAN.

The build is tracked as Vikunja tasks `MNEM-1` … `MNEM-25`. See [BUILD.md](BUILD.md).
