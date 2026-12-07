"""Run Mnemos: python -m mnemos --config config.example.yaml"""

from __future__ import annotations

import argparse

import uvicorn

from mnemos.app import create_app
from mnemos.config import load_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Mnemos memory service")
    parser.add_argument("--config", default="config.example.yaml")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()
    settings = load_settings(args.config)
    host = args.host or settings.server.host
    port = args.port or settings.server.port
    uvicorn.run(create_app(settings), host=host, port=port)


if __name__ == "__main__":
    main()
