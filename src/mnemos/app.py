"""FastAPI application. Agents talk only to this process."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import Response

from mnemos import __version__
from mnemos.api import router
from mnemos.auth import install_auth
from mnemos.config import Settings
from mnemos.mcp_server import router as mcp_router
from mnemos.metrics import CONTENT_TYPE, render as render_metrics
from mnemos.review import install_review
from mnemos.runtime import Runtime


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = Runtime(settings)
        yield
        app.state.runtime.close()

    app = FastAPI(title="Mnemos", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    install_auth(app, settings)
    app.include_router(router)
    app.include_router(mcp_router)
    install_review(app)

    @app.get("/metrics")
    def metrics(request: Request) -> Response:
        return Response(render_metrics(request.app.state.runtime), media_type=CONTENT_TYPE)

    @app.get("/health")
    def health(request: Request) -> dict:
        runtime: Runtime = request.app.state.runtime
        return {
            "status": "ok",
            "service": "mnemos",
            "version": __version__,
            "qdrant": runtime.store.mode,
            "embedder": runtime.embedder.mode,
            "reranker": runtime.reranker.mode,
        }

    return app
