"""Host and Origin checks for the (unauthenticated) admin listener.

The admin listener trusts anyone who can reach it. Even on loopback that would let any
web page open in your browser talk to it (CSRF, DNS rebinding), so we require:

* the ``Host`` header names this listener (loopback names plus ``admin.allowed_hosts``), unless
  ``allowed_hosts`` contains ``*``, which is the default: the filter is opt-in;
* state-changing requests and WebSocket upgrades that carry an ``Origin`` have one that
  matches the ``Host`` (same origin).
"""

from __future__ import annotations

from collections.abc import Iterable
from urllib.parse import urlsplit

from starlette.types import ASGIApp, Receive, Scope, Send

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def _hostname(value: str) -> str:
    """Hostname from a Host header or URL netloc, lowercased, without port or brackets."""
    value = value.strip().lower()
    if value.startswith("["):  # [::1]:4001
        return value[1 : value.find("]")] if "]" in value else value
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


class AdminGuard:
    def __init__(self, app: ASGIApp, allowed_hosts: Iterable[str] = ()) -> None:
        self.app = app
        hosts = {h.lower() for h in allowed_hosts}
        self.allow_any = "*" in hosts
        self.allowed = LOOPBACK_HOSTS | {_hostname(h) for h in hosts}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        host = _hostname(headers.get("host", ""))
        if not self.allow_any and host not in self.allowed:
            await self._reject(scope, send, 400, "Host not allowed")
            return

        needs_origin_check = scope["type"] == "websocket" or scope["method"] not in SAFE_METHODS
        origin = headers.get("origin")
        if needs_origin_check and origin is not None:
            origin_host = _hostname(urlsplit(origin).netloc) if origin != "null" else ""
            if origin_host != host:
                await self._reject(scope, send, 403, "Cross-origin request rejected")
                return

        await self.app(scope, receive, send)

    @staticmethod
    async def _reject(scope: Scope, send: Send, status: int, message: str) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008, "reason": message})
            return
        body = message.encode()
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"text/plain; charset=utf-8"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
