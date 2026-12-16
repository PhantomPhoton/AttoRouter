"""OpenAI-shaped errors."""

from __future__ import annotations

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..core.errors import ProxyError
from . import translate


def is_anthropic_path(path: str) -> bool:
    return path == "/v1/messages" or path.startswith("/v1/messages/")


def is_ollama_path(path: str) -> bool:
    return path.startswith("/api/")


def error_response(
    exc: ProxyError,
    request_id: str | None = None,
    *,
    anthropic: bool = False,
    ollama: bool = False,
) -> JSONResponse:
    headers = dict(exc.headers)
    if request_id:
        headers["x-attorouter-request-id"] = request_id
    if anthropic:
        body = translate.anthropic_error_body(exc.status, exc.message)
    elif ollama:
        body = {"error": exc.message}
    else:
        body = exc.body()
    return JSONResponse(body, status_code=exc.status, headers=headers)


async def proxy_error_handler(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ProxyError)
    return error_response(
        exc,
        getattr(request.state, "request_id", None),
        anthropic=is_anthropic_path(request.url.path),
        ollama=is_ollama_path(request.url.path),
    )


async def http_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Render Starlette's own 404/405 in the OpenAI error shape too."""
    assert isinstance(exc, StarletteHTTPException)
    kind = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
    return error_response(
        ProxyError(exc.status_code, str(exc.detail), code=kind),
        getattr(request.state, "request_id", None),
        anthropic=is_anthropic_path(request.url.path),
        ollama=is_ollama_path(request.url.path),
    )
