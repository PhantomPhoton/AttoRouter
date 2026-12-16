"""Access-key authentication for the service listener."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Request

from ..config.schema import AccessKey
from ..core import Runtime
from ..security import verify_key
from .errors import ProxyError


@dataclass(frozen=True)
class Principal:
    name: str
    priority: int
    key: AccessKey | None

    def allows(self, model: str) -> bool:
        if self.key is None or self.key.models is None:
            return True
        return model in self.key.models


def _presented_key(request: Request) -> str | None:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() == "bearer" and token.strip():
        return token.strip()
    api_key = request.headers.get("x-api-key", "").strip()
    return api_key or None


def _refuse(message: str, code: str) -> ProxyError:
    return ProxyError(
        401,
        message,
        type="authentication_error",
        code=code,
        headers={"www-authenticate": "Bearer"},
    )


def authenticate(request: Request, runtime: Runtime) -> Principal:
    """Match the presented key. A key with an empty secret is *open*: it takes requests that
    present no key, or one that matches no other key (SDKs insist on sending something)."""
    if not runtime.keys:
        raise _refuse("No access keys are configured on this server.", "no_access_keys")

    presented = _presented_key(request)
    matched: AccessKey | None = None
    open_key: AccessKey | None = None
    for key in runtime.keys:  # check every key so timing doesn't reveal which one matched
        if key.is_open:
            open_key = open_key or key
        elif presented is not None and verify_key(presented, key.key) and matched is None:
            matched = key
    if matched is None and open_key is not None:
        matched = open_key
    if matched is None:
        if presented is None:
            raise _refuse(
                "Missing API key. Send it as 'Authorization: Bearer <key>'.", "missing_api_key"
            )
        raise _refuse("Invalid API key.", "invalid_api_key")
    if not matched.enabled:
        raise _refuse("Invalid API key.", "invalid_api_key")
    return Principal(matched.name, matched.priority, matched)
