"""Run the service and admin listeners side by side in one event loop."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
from collections.abc import Iterator

import uvicorn

from .admin import create_admin_app
from .config import LoadedConfig
from .core import Runtime
from .service import create_service_app

log = logging.getLogger("attorouter")


class _Server(uvicorn.Server):
    """A uvicorn server that leaves signal handling to us (two servers share one process)."""

    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield


def build_servers(loaded: LoadedConfig) -> list[uvicorn.Server]:
    cfg = loaded.config
    runtime = Runtime(loaded)  # one runtime (scheduler, health) shared by both listeners
    servers: list[uvicorn.Server] = [
        _Server(
            uvicorn.Config(
                create_service_app(loaded, runtime),
                host=cfg.server.host,
                port=cfg.server.port,
                log_level="info",
                access_log=False,
            )
        )
    ]
    if cfg.admin.enabled:
        where: dict[str, object] = (
            {"uds": cfg.admin.socket}
            if cfg.admin.socket
            else {"host": cfg.admin.host, "port": cfg.admin.port}
        )
        servers.append(
            _Server(
                uvicorn.Config(
                    create_admin_app(loaded, runtime), log_level="info", access_log=False, **where
                )
            )
        )
    return servers


def describe_listeners(loaded: LoadedConfig) -> list[str]:
    cfg = loaded.config
    lines = [f"service listener: http://{cfg.server.host}:{cfg.server.port}"]
    if not cfg.admin.enabled:
        lines.append("admin listener: disabled")
    elif cfg.admin.socket:
        lines.append(f"admin listener: unix socket {cfg.admin.socket}")
    else:
        lines.append(
            f"admin listener: http://{cfg.admin.host}:{cfg.admin.port} (no authentication)"
        )
    return lines


async def serve(loaded: LoadedConfig) -> None:
    servers = build_servers(loaded)
    for line in describe_listeners(loaded):
        log.info(line)
    if loaded.config.admin.enabled and loaded.config.admin.allow_remote:
        log.warning(
            "admin.allow_remote is set: the admin listener has no authentication, "
            "so only expose it behind a reverse proxy that authenticates"
        )

    def stop() -> None:
        for server in servers:
            server.should_exit = True

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop)
        except NotImplementedError:
            pass

    tasks = [asyncio.create_task(server.serve()) for server in servers]
    done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    stop()  # if one listener stopped, stop the other
    await asyncio.gather(*tasks)
    for task in done:
        task.result()
