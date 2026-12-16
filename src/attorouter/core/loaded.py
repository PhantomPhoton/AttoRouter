"""Which models an Ollama upstream currently has loaded (``GET /api/ps``), and with what window.

Loading a model into VRAM takes seconds, so among otherwise-equal members the scheduler
prefers one that already has the model. This is only a tiebreak (see ``Scheduler``): it never
overrides tier order, ``select: first``, session affinity or capacity. The snapshot is polled,
so it can be a few seconds stale; a failed poll means "unknown", which prefers nothing.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable, Iterable, Mapping

import httpx

from ..config.schema import Upstream

log = logging.getLogger("attorouter.loaded")

POLL_TIMEOUT = 5.0


def normalize(model: str | None) -> str:
    """Ollama treats ``llama3`` and ``llama3:latest`` as the same model."""
    model = model or ""
    return model.removesuffix(":latest")


class LoadedModels:
    def __init__(self) -> None:
        self._loaded: dict[str, dict[str, int | None]] = {}  # upstream -> model -> window

    def known(self, upstream: str) -> bool:
        return upstream in self._loaded

    def is_loaded(self, upstream: str, model: str | None) -> bool:
        return normalize(model) in self._loaded.get(upstream, ())

    def replace(self, upstream: str, models: Iterable[str] | Mapping[str, int | None]) -> bool:
        """Store a fresh snapshot (names, or name -> context window); True if it differs."""
        windows = models if isinstance(models, Mapping) else dict.fromkeys(models)
        new = {normalize(m): w for m, w in windows.items()}
        changed = self._loaded.get(upstream) != new
        self._loaded[upstream] = new
        return changed

    def forget(self, upstream: str) -> bool:
        return self._loaded.pop(upstream, None) is not None

    def note_used(self, upstream: str, model: str | None) -> None:
        """A request just went there, so the model is (about to be) loaded: don't scatter a
        burst across boxes while waiting for the next poll."""
        if upstream in self._loaded:
            self._loaded[upstream].setdefault(normalize(model), None)

    def models(self, upstream: str) -> list[str]:
        return sorted(self._loaded.get(upstream, ()))

    def windows(self, upstream: str) -> dict[str, int | None]:
        """Each loaded model with the context window it runs with, where the server says."""
        return dict(sorted(self._loaded.get(upstream, {}).items()))


def _window(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def polled(upstream: Upstream) -> bool:
    return upstream.type == "ollama" and upstream.loaded_poll > 0


def _spec(upstream: Upstream) -> tuple[object, ...]:
    return (
        upstream.base_url,
        upstream.api_key,
        tuple(sorted(upstream.headers.items())),
        upstream.loaded_poll,
    )


class LoadedPoller:
    def __init__(
        self,
        loaded: LoadedModels,
        on_change: Callable[[str], None] = lambda name: None,
    ) -> None:
        self.loaded = loaded
        self._on_change = on_change
        self._upstreams: dict[str, Upstream] = {}
        self._clients: dict[str, httpx.AsyncClient] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._running = False

    async def poll_once(self, name: str) -> None:
        upstream, client = self._upstreams.get(name), self._clients.get(name)
        if upstream is None or client is None:
            return
        headers = dict(upstream.headers)
        if upstream.api_key:
            headers["authorization"] = f"Bearer {upstream.api_key}"
        try:
            response = await client.get(
                f"{upstream.base_url}/api/ps",
                headers=headers,
                timeout=httpx.Timeout(POLL_TIMEOUT, connect=upstream.timeout.connect),
            )
            response.raise_for_status()
            entries = response.json().get("models", [])
            names = {
                (e.get("model") or e.get("name")): _window(e.get("context_length"))
                for e in entries
                if isinstance(e, dict) and (e.get("model") or e.get("name"))
            }
        except (httpx.HTTPError, ValueError, AttributeError):
            changed = self.loaded.forget(name)
        else:
            changed = self.loaded.replace(name, names)
        if changed:
            self._on_change(name)

    async def _loop(self, name: str) -> None:
        while True:
            await self.poll_once(name)
            interval = self._upstreams[name].loaded_poll if name in self._upstreams else 5.0
            await asyncio.sleep(interval)

    def _start(self, name: str) -> None:
        if name not in self._tasks and polled(self._upstreams[name]):
            self._tasks[name] = asyncio.create_task(self._loop(name), name=f"loaded-{name}")

    def _stop(self, name: str) -> None:
        task = self._tasks.pop(name, None)
        if task is not None:
            task.cancel()
        if self.loaded.forget(name):
            self._on_change(name)

    def start(self) -> None:
        self._running = True
        for name in self._upstreams:
            self._start(name)

    def reconfigure(
        self, upstreams: dict[str, Upstream], clients: dict[str, httpx.AsyncClient]
    ) -> None:
        old = self._upstreams
        self._upstreams, self._clients = upstreams, clients
        for name in [n for n in old if n not in upstreams]:
            self._stop(name)
        for name, upstream in upstreams.items():
            before = old.get(name)
            if (
                before is not None
                and polled(before) == polled(upstream)
                and (not polled(upstream) or _spec(before) == _spec(upstream))
            ):
                continue
            self._stop(name)
            if self._running:
                self._start(name)

    async def stop(self) -> None:
        self._running = False
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._tasks.clear()
