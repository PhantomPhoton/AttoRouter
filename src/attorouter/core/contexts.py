"""Context windows discovered from the servers themselves (``context: auto``).

A llama.cpp server (and anything built on it, such as Unsloth) reports the window it is
running with in ``GET /props``. That number changes when the server is restarted with other
settings, so it is polled rather than read once. The window is per request: llama.cpp divides
``--ctx-size`` across ``--parallel`` slots and ``/props`` already reports the per-slot figure.

A window you write in the config always wins. A server that does not answer (or is not a
llama.cpp) simply has no discovered window, which means "don't filter on context", exactly
as if none were declared. After a failed poll the last known value is kept: a server that is
down is not eligible anyway, and its previous window is a better guess than none.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable
from typing import Any, NamedTuple

import httpx

from ..config.schema import Upstream
from .capabilities import Caps, props_caps

log = logging.getLogger("attorouter.contexts")

POLL_TIMEOUT = 5.0


class ModelWindow(NamedTuple):
    """What a loaded model can take: the full window, and max input if the server said."""

    total: int | None  # full context (n_ctx / context_length)
    max_total: int | None = None  # absolute max (max_context_length), when reported
    max_input: int | None = None  # max input tokens when reported (max_input_tokens)


def input_room(total: int | None, max_input: int | None, reserved: int) -> int | None:
    """Largest prompt that still leaves ``reserved`` tokens for the reply."""
    if max_input is not None:
        return max_input
    if total is None:
        return None
    return max(0, total - reserved)


class ContextWindows:
    def __init__(self) -> None:
        self._windows: dict[str, int] = {}
        self._loaded: dict[str, dict[str, ModelWindow]] = {}  # upstream -> model -> windows
        self._caps: dict[str, Caps] = {}  # upstream -> what its /props says the model can do

    def get(self, upstream: str) -> int | None:
        return self._windows.get(upstream)

    def set(self, upstream: str, window: int) -> int | None:
        """Store a window; returns the previous one."""
        previous = self._windows.get(upstream)
        self._windows[upstream] = window
        return previous

    def forget(self, upstream: str) -> bool:
        gone = self._loaded.pop(upstream, None) is not None
        gone = self._caps.pop(upstream, None) is not None or gone
        return self._windows.pop(upstream, None) is not None or gone

    def caps(self, upstream: str) -> Caps | None:
        return self._caps.get(upstream)

    def set_caps(self, upstream: str, caps: Caps) -> bool:
        changed = self._caps.get(upstream) != caps
        self._caps[upstream] = caps
        return changed

    def loaded(self, upstream: str) -> dict[str, ModelWindow] | None:
        """The models the server reports as loaded, each with its windows; None if unknown."""
        found = self._loaded.get(upstream)
        return None if found is None else dict(sorted(found.items()))

    def set_loaded(self, upstream: str, models: dict[str, ModelWindow]) -> bool:
        """Store what is loaded; True if that differs from before."""
        changed = self._loaded.get(upstream) != models
        self._loaded[upstream] = models
        return changed


def auto(upstream: Upstream) -> bool:
    return upstream.context == "auto"


def props_url(upstream: Upstream) -> str:
    """``http://host:8080/v1`` and ``http://host:8080`` both live next to ``/props``."""
    base = (upstream.base_url or "").rstrip("/")
    return f"{base.removesuffix('/v1')}/props"


def parse_props(data: Any) -> int | None:
    """The per-request window out of a ``/props`` reply, or None if it carries none."""
    if not isinstance(data, dict):
        return None
    settings = data.get("default_generation_settings")
    candidates = (
        settings.get("n_ctx") if isinstance(settings, dict) else None,
        data.get("n_ctx"),
    )
    for value in candidates:
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


def props_model(data: Any) -> str | None:
    """The name of the model a ``/props`` reply says is loaded."""
    if not isinstance(data, dict):
        return None
    alias = data.get("model_alias")
    if isinstance(alias, str) and alias:
        return alias
    path = data.get("model_path")
    return path.replace("\\", "/").rsplit("/", 1)[-1] if isinstance(path, str) and path else None


def _positive_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def parse_loaded_models(data: Any) -> dict[str, ModelWindow] | None:
    """The loaded models of a ``/v1/models`` reply, with the windows they carry.

    ``context_length`` is the runtime window; ``max_context_length`` (when present) is the
    absolute max; ``max_input_tokens`` is max input when the server says. Only servers that mark
    models as loaded (``loaded: true`` or ``status.value: loaded``) tell us."""
    items = data.get("data") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return None
    marked = False
    out: dict[str, ModelWindow] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        flag, status = item.get("loaded"), item.get("status")
        if isinstance(flag, bool):
            is_loaded = flag
        elif isinstance(status, dict) and isinstance(status.get("value"), str):
            is_loaded = status["value"] == "loaded"
        else:
            continue
        marked = True
        name = item.get("id") or item.get("name") or item.get("model")
        if not is_loaded or not isinstance(name, str) or not name:
            continue
        quant = item.get("quant")
        if isinstance(quant, str) and quant and not name.endswith(f":{quant}"):
            name = f"{name}:{quant}"
        total = _positive_int(item.get("context_length"))
        max_total = _positive_int(item.get("max_context_length"))
        max_input = _positive_int(item.get("max_input_tokens"))
        if total is None and max_total is not None:
            total = max_total  # some listings only give the absolute max
        out[name] = ModelWindow(total=total, max_total=max_total, max_input=max_input)
    return out if marked else None


def _spec(upstream: Upstream) -> tuple[object, ...]:
    return (
        upstream.base_url,
        upstream.api_key,
        tuple(sorted(upstream.headers.items())),
        upstream.context_poll,
    )


class ContextPoller:
    def __init__(
        self,
        windows: ContextWindows,
        on_change: Callable[[str], None] = lambda name: None,
    ) -> None:
        self.windows = windows
        self._on_change = on_change
        self._upstreams: dict[str, Upstream] = {}
        self._clients: dict[str, httpx.AsyncClient] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._wake: dict[str, asyncio.Event] = {}
        self._warned: set[str] = set()
        self._running = False

    async def poll_once(self, name: str) -> None:
        upstream, client = self._upstreams.get(name), self._clients.get(name)
        if upstream is None or client is None:
            return
        headers = dict(upstream.headers)
        if upstream.api_key:
            headers["authorization"] = f"Bearer {upstream.api_key}"
        timeout = httpx.Timeout(POLL_TIMEOUT, connect=upstream.timeout.connect)
        window: int | None = None
        model: str | None = None
        caps: Caps | None = None
        failure: Exception | None = None
        try:
            response = await client.get(props_url(upstream), headers=headers, timeout=timeout)
            response.raise_for_status()
            props = response.json()
            window, model, caps = parse_props(props), props_model(props), props_caps(props)
            if window is None:
                raise ValueError("no n_ctx in the reply")
        except (httpx.HTTPError, ValueError) as exc:
            failure = exc
        loaded_changed = await self._poll_loaded(
            name, upstream, client, headers, timeout, model, window
        )
        if caps is not None and self.windows.set_caps(name, caps):
            loaded_changed = True
        if failure is not None:
            exc = failure
            if loaded_changed:
                self._on_change(name)
            if name not in self._warned and self.windows.get(name) is None:
                self._warned.add(name)
                log.warning(
                    "upstream %s: could not read its context window from /props (%s); "
                    "requests are not filtered on its context until it can be read",
                    name,
                    exc if isinstance(exc, ValueError) else type(exc).__name__,
                )
            return
        assert window is not None
        self._warned.discard(name)
        previous = self.windows.set(name, window)
        if previous != window or loaded_changed:
            if previous is None:
                log.info("upstream %s: context window is %d tokens", name, window)
            else:
                log.warning(
                    "upstream %s: context window changed from %d to %d tokens",
                    name,
                    previous,
                    window,
                )
            self._on_change(name)

    async def _poll_loaded(
        self,
        name: str,
        upstream: Upstream,
        client: httpx.AsyncClient,
        headers: dict[str, str],
        limits: httpx.Timeout,
        model: str | None,
        window: int | None,
    ) -> bool:
        """Which models are loaded, and with what window. True if that changed.

        ``/v1/models`` says so on servers that mark loaded models; otherwise the one model
        ``/props`` names runs with the window ``/props`` gave. A failed poll keeps what we had."""
        loaded: dict[str, ModelWindow] | None = None
        try:
            response = await client.get(
                f"{(upstream.base_url or '').rstrip('/')}/models", headers=headers, timeout=limits
            )
            response.raise_for_status()
            loaded = parse_loaded_models(response.json())
        except (httpx.HTTPError, ValueError):
            pass
        if loaded is not None and len(loaded) == 1 and window is not None:
            (only,) = loaded
            if loaded[only].total is None:
                # one model, one window: /props is that model's total
                loaded = {only: loaded[only]._replace(total=window)}
        if loaded is None and model is not None and window is not None:
            loaded = {model: ModelWindow(total=window)}
        return loaded is not None and self.windows.set_loaded(name, loaded)

    def nudge(self) -> None:
        """Poll again now (an upstream may just have restarted)."""
        for event in self._wake.values():
            event.set()

    async def _loop(self, name: str) -> None:
        wake = self._wake[name]
        while True:
            await self.poll_once(name)
            wake.clear()
            interval = self._upstreams[name].context_poll if name in self._upstreams else 15.0
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(wake.wait(), interval)

    def _start(self, name: str) -> None:
        upstream = self._upstreams[name]
        if name in self._tasks or not (auto(upstream) and upstream.context_poll > 0):
            return
        self._wake[name] = asyncio.Event()
        self._tasks[name] = asyncio.create_task(self._loop(name), name=f"context-{name}")

    def _stop(self, name: str) -> None:
        task = self._tasks.pop(name, None)
        if task is not None:
            task.cancel()
        self._wake.pop(name, None)
        self._warned.discard(name)
        if self.windows.forget(name):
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
                and auto(before) == auto(upstream)
                and (not auto(upstream) or _spec(before) == _spec(upstream))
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
        self._wake.clear()
