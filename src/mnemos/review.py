"""One review page. Filtering and invalidate live here; there is no other admin UI."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

_PAGE = (Path(__file__).parent / "review.html").read_text(encoding="utf-8")


def install_review(app: FastAPI) -> None:
    @app.get("/review", response_class=HTMLResponse)
    def review() -> str:
        return _PAGE
