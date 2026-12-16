"""What each model can do (tools, vision, thinking, audio), and what a request needs.

A member's capabilities come from, in order: what the config says (``capabilities`` on the
member or its group), what the upstream reports about the model (Ollama's ``/api/show``,
Anthropic's models API, llama.cpp's ``/props``), else nothing is known.

Knowledge is three-valued per capability, because the two uses need different things:

* **placement** only skips a member that is *known* to lack something the request needs. A
  member we know nothing about stays eligible, as a window of ``None`` does for context;
* **reporting** only claims what is *known* to be supported.

``Caps.yes`` is what a source says the model can do, ``Caps.no`` what it says it cannot (a source
that lists a model's capabilities is complete for the capabilities it covers; one that doesn't
mention a thing says nothing about it).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import httpx

from ..config.schema import Upstream

log = logging.getLogger("attorouter.capabilities")

CAPABILITIES = ("tools", "vision", "thinking", "audio")
POLL_INTERVAL = 300.0  # models rarely change what they can do; a restart or recovery re-reads
POLL_TIMEOUT = 5.0


@dataclass(frozen=True)
class Caps:
    yes: frozenset[str] = frozenset()
    no: frozenset[str] = frozenset()

    @property
    def known(self) -> bool:
        return bool(self.yes or self.no)


UNKNOWN = Caps()


def explicit(names: Iterable[str]) -> Caps:
    """What the config says: exactly these, and nothing else."""
    yes = frozenset(names)
    return Caps(yes, frozenset(CAPABILITIES) - yes)


def discovered(yes: Iterable[str], covers: Iterable[str]) -> Caps:
    """What a server reported: ``yes`` out of the capabilities it says anything about."""
    covered = frozenset(covers)
    found = frozenset(yes) & covered
    return Caps(found, covered - found)


def superset(members: list[Caps]) -> frozenset[str]:
    """Capabilities at least one member is known to have."""
    return frozenset().union(*(m.yes for m in members)) if members else frozenset()


def guaranteed(members: list[Caps]) -> frozenset[str]:
    """Capabilities every member is known to have."""
    if not members:
        return frozenset()
    return frozenset.intersection(*(m.yes for m in members))


def lacking(members: list[Caps]) -> frozenset[str]:
    """Capabilities every member is known not to have."""
    if not members:
        return frozenset()
    return frozenset.intersection(*(m.no for m in members))


# ------------------------------------------------------------- what a request needs

_CHAT_SUFFIXES = ("/chat/completions", "/messages", "/responses", "/api/chat", "/api/generate")
_IMAGE_PARTS = ("image_url", "image", "input_image")


def _parts(content: Any) -> Iterable[dict[str, Any]]:
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict):
                yield part
                if isinstance(part.get("content"), list):  # an Anthropic tool_result's content
                    yield from _parts(part["content"])


def required(suffix: str, body: dict[str, Any]) -> frozenset[str]:
    """The capabilities this request cannot be served without."""
    if suffix not in _CHAT_SUFFIXES:
        return frozenset()
    need: set[str] = set()
    for name in ("tools", "functions"):
        if isinstance(body.get(name), list) and body[name]:
            need.add("tools")
    if body.get("images"):  # Ollama /api/generate
        need.add("vision")
    holders: list[Any] = []
    for name in ("messages", "input"):
        if isinstance(body.get(name), list):
            holders.extend(body[name])
    for item in holders:
        if not isinstance(item, dict):
            continue
        if item.get("images"):  # Ollama /api/chat
            need.add("vision")
        for part in _parts(item.get("content")):
            kind = part.get("type")
            if kind in _IMAGE_PARTS:
                need.add("vision")
            elif kind == "input_audio":
                need.add("audio")
    return frozenset(need)


# -------------------------------------------------------- what upstreams report


def ollama_caps(data: Any) -> Caps | None:
    """An Ollama ``/api/show`` reply: its ``capabilities`` list is complete for these four."""
    listed = data.get("capabilities") if isinstance(data, dict) else None
    if not isinstance(listed, list):
        return None
    return discovered((c for c in listed if isinstance(c, str)), ("tools", "vision", "thinking"))


def anthropic_caps(data: Any) -> Caps | None:
    """An Anthropic ``/v1/models/{id}`` reply. Every Messages API model takes tools; image input
    and thinking are listed under ``capabilities`` when the API says."""
    if not isinstance(data, dict) or data.get("type") not in (None, "model"):
        return None
    yes = {"tools"}
    covers = {"tools"}
    reported = data.get("capabilities")
    if isinstance(reported, dict):
        for field, cap in (("image_input", "vision"), ("thinking", "thinking")):
            entry = reported.get(field)
            if isinstance(entry, dict) and isinstance(entry.get("supported"), bool):
                covers.add(cap)
                if entry["supported"]:
                    yes.add(cap)
    return discovered(yes, covers)


def props_caps(data: Any) -> Caps | None:
    """A llama.cpp ``/props`` reply: ``modalities`` (vision, audio) and, in newer builds, the chat
    template's ``chat_template_caps`` (tool support)."""
    if not isinstance(data, dict):
        return None
    yes: set[str] = set()
    covers: set[str] = set()
    modalities = data.get("modalities")
    if isinstance(modalities, dict):
        for field, cap in (("vision", "vision"), ("audio", "audio")):
            if isinstance(modalities.get(field), bool):
                covers.add(cap)
                if modalities[field]:
                    yes.add(cap)
    template = data.get("chat_template_caps")
    if isinstance(template, dict):
        for field in ("supports_tool_calls", "supports_tools"):
            if isinstance(template.get(field), bool):
                covers.add("tools")
                if template[field]:
                    yes.add("tools")
    return discovered(yes, covers) if covers else None


class CapabilityStore:
    """What upstreams reported about their models: ``(upstream, model) -> Caps``."""

    def __init__(self) -> None:
        self._found: dict[tuple[str, str], Caps] = {}

    def get(self, upstream: str, model: str) -> Caps | None:
        return self._found.get((upstream, model))

    def set(self, upstream: str, model: str, caps: Caps) -> bool:
        changed = self._found.get((upstream, model)) != caps
        self._found[(upstream, model)] = caps
        return changed

    def forget(self, upstream: str) -> bool:
        gone = [key for key in self._found if key[0] == upstream]
        for key in gone:
            del self._found[key]
        return bool(gone)


def polled(upstream: Upstream) -> bool:
    return upstream.type in ("ollama", "anthropic")


def _spec(upstream: Upstream, models: list[str]) -> tuple[object, ...]:
    return (
        upstream.type,
        upstream.base_url,
        upstream.api_key,
        tuple(sorted(upstream.headers.items())),
        upstream.anthropic_version,
        tuple(models),
    )


class CapabilityPoller:
    """Asks Ollama and Anthropic upstreams what each model they serve can do.

    Slow to change, so it reads every few minutes and again when an upstream recovers. A
    failed read keeps what was learnt before."""

    def __init__(
        self, store: CapabilityStore, on_change: Callable[[str], None] = lambda name: None
    ) -> None:
        self.store = store
        self._on_change = on_change
        self._upstreams: dict[str, Upstream] = {}
        self._models: dict[str, list[str]] = {}
        self._clients: dict[str, httpx.AsyncClient] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._wake: dict[str, asyncio.Event] = {}
        self._running = False

    def _headers(self, upstream: Upstream) -> dict[str, str]:
        headers: dict[str, str] = {}
        if upstream.type == "anthropic":
            headers["x-api-key"] = upstream.api_key or ""
            headers["anthropic-version"] = upstream.anthropic_version
        elif upstream.api_key:
            headers["authorization"] = f"Bearer {upstream.api_key}"
        headers.update(upstream.headers)
        return headers

    async def _read(self, upstream: Upstream, client: httpx.AsyncClient, model: str) -> Caps | None:
        base = (upstream.base_url or "").rstrip("/")
        timeout = httpx.Timeout(POLL_TIMEOUT, connect=upstream.timeout.connect)
        headers = self._headers(upstream)
        try:
            if upstream.type == "ollama":
                response = await client.post(
                    f"{base}/api/show", json={"model": model}, headers=headers, timeout=timeout
                )
                parse = ollama_caps
            else:
                response = await client.get(
                    f"{base}/v1/models/{model}", headers=headers, timeout=timeout
                )
                parse = anthropic_caps
            response.raise_for_status()
            return parse(response.json())
        except (httpx.HTTPError, ValueError):
            return None

    async def poll_once(self, name: str) -> None:
        upstream, client = self._upstreams.get(name), self._clients.get(name)
        if upstream is None or client is None or not polled(upstream):
            return
        changed = False
        for model in self._models.get(name, []):
            caps = await self._read(upstream, client, model)
            if caps is not None and self.store.set(name, model, caps):
                changed = True
        if changed:
            self._on_change(name)

    def nudge(self) -> None:
        for event in self._wake.values():
            event.set()

    async def _loop(self, name: str) -> None:
        wake = self._wake[name]
        while True:
            await self.poll_once(name)
            wake.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(wake.wait(), POLL_INTERVAL)

    def _start(self, name: str) -> None:
        if name in self._tasks or not polled(self._upstreams[name]):
            return
        self._wake[name] = asyncio.Event()
        self._tasks[name] = asyncio.create_task(self._loop(name), name=f"capabilities-{name}")

    def _stop(self, name: str) -> None:
        task = self._tasks.pop(name, None)
        if task is not None:
            task.cancel()
        self._wake.pop(name, None)
        if self.store.forget(name):
            self._on_change(name)

    def start(self) -> None:
        self._running = True
        for name in self._upstreams:
            self._start(name)

    def reconfigure(
        self,
        upstreams: dict[str, Upstream],
        clients: dict[str, httpx.AsyncClient],
        models: dict[str, list[str]],
    ) -> None:
        old, old_models = self._upstreams, self._models
        self._upstreams, self._clients, self._models = upstreams, clients, models
        for name in [n for n in old if n not in upstreams]:
            self._stop(name)
        for name, upstream in upstreams.items():
            before = old.get(name)
            if before is not None and _spec(before, old_models.get(name, [])) == _spec(
                upstream, models.get(name, [])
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
