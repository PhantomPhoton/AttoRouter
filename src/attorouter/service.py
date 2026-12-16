"""The service listener's ASGI app (the client-facing API)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import LoadedConfig
from .core import Runtime
from .proxy import build_router
from .proxy.errors import ProxyError, http_exception_handler, proxy_error_handler


def create_service_app(loaded: LoadedConfig, runtime: Runtime | None = None) -> FastAPI:
    """``runtime`` is shared with the admin app when both run in one process."""
    runtime = runtime or Runtime(loaded)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        runtime.start()
        yield
        await runtime.aclose()

    app = FastAPI(
        title="AttoRouter",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.loaded = loaded
    app.state.runtime = runtime
    app.add_exception_handler(ProxyError, proxy_error_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    app.include_router(build_router(runtime))
    return app
