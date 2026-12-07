"""Bearer keys, stored hashed, bound to banks and to agent or admin scope."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from mnemos.config import KeyConfig, Settings

_BANK = re.compile(r"/banks/([^/]+)")


@dataclass(frozen=True)
class Principal:
    name: str
    banks: frozenset[str]
    scope: str  # agent | admin

    def allows(self, bank: str) -> bool:
        return "*" in self.banks or bank in self.banks

    @property
    def is_admin(self) -> bool:
        return self.scope == "admin"


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class AuthIndex:
    """Lookup by hash only. The plaintext token is not retained."""

    def __init__(self, keys: list[KeyConfig]):
        self._by_hash: dict[str, Principal] = {}
        for key in keys:
            self._by_hash[hash_token(key.token)] = Principal(
                name=key.name,
                banks=frozenset(key.banks),
                scope=key.scope,
            )

    def resolve(self, token: str) -> Principal | None:
        return self._by_hash.get(hash_token(token))


def bank_from_path(path: str) -> str | None:
    match = _BANK.search(path)
    return match.group(1) if match else None


def install_auth(app: FastAPI, settings: Settings) -> AuthIndex:
    index = AuthIndex(settings.keys)
    app.state.auth = index

    @app.middleware("http")
    async def bearer(request, call_next):
        path = request.url.path
        protected = path.startswith("/v1") or path.startswith("/mcp")
        if not protected:
            return await call_next(request)
        header = request.headers.get("authorization", "")
        if not header.lower().startswith("bearer "):
            return JSONResponse({"detail": "missing bearer token"}, status_code=401)
        token = header.split(" ", 1)[1].strip()
        principal = index.resolve(token)
        if principal is None:
            return JSONResponse({"detail": "invalid bearer token"}, status_code=401)
        if path.startswith("/mcp/admin") and not principal.is_admin:
            return JSONResponse({"detail": "admin scope required"}, status_code=403)
        bank = bank_from_path(path)
        if bank is not None and not principal.allows(bank):
            return JSONResponse({"detail": "key is not bound to this bank"}, status_code=403)
        request.state.principal = principal
        return await call_next(request)

    return index
