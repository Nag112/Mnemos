"""FastAPI application. Agents talk only to this process."""

from __future__ import annotations

from fastapi import FastAPI

from mnemos import __version__
from mnemos.config import Settings


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    app = FastAPI(title="Mnemos", version=__version__)
    app.state.settings = settings

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "service": "mnemos", "version": __version__}

    return app
