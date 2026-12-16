"""Upstream health: active probes, passive request outcomes, and hysteresis.

States: ``unknown`` (not probed yet), ``healthy``, ``unhealthy``. Pausing is separate (see the
runtime) and is shown on top of whatever the health state is.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx

from ..config.schema import Upstream
from .metrics import Metrics

log = logging.getLogger("attorouter.health")

PROBE_READ_TIMEOUT = 10.0
UNKNOWN, HEALTHY, UNHEALTHY = "unknown", "healthy", "unhealthy"


def _timeout_budget(exc: BaseException, limits: httpx.Timeout | None) -> str | None:
    """Which probe timeout fired, with the configured limit (httpx messages are often empty)."""
    if limits is None:
        return None
    if isinstance(exc, httpx.ConnectTimeout):
        return f"connect={limits.connect}s"
    if isinstance(exc, httpx.ReadTimeout):
        return f"read={limits.read}s"
    if isinstance(exc, httpx.WriteTimeout):
        return f"write={limits.write}s"
    if isinstance(exc, httpx.PoolTimeout):
        return f"pool={limits.pool}s"
    return f"connect={limits.connect}s read={limits.read}s"


def _probe_error(
    kind: str, url: str, exc: BaseException, limits: httpx.Timeout | None = None
) -> str:
    """A probe failure string that names the URL, timeout budget, and underlying exception."""
    budget = _timeout_budget(exc, limits)
    detail = str(exc).strip()
    bits = [f"{kind} ({type(exc).__name__})", url]
    if budget:
        bits.append(f"after {budget}")
    if detail:
        bits.append(detail)
    elif not budget:
        bits.append(repr(exc))
    return " ".join(bits)


@dataclass
class UpstreamHealth:
    state: str
    consecutive_failures: int = 0
    consecutive_successes: int = 0
    last_error: str | None = None
    last_probe: float | None = None  # wall clock, for display
    last_change: float = field(default_factory=time.time)


def probe_request(upstream: Upstream) -> tuple[str, dict[str, str]] | None:
    """The URL (and headers) for an active probe, or None when probing is off."""
    mode = upstream.health.probe
    if mode == "none":
        return None
    base = upstream.base_url
    assert base is not None
    headers: dict[str, str] = {}
    if upstream.type == "anthropic":
        headers["x-api-key"] = upstream.api_key or ""
        headers["anthropic-version"] = upstream.anthropic_version
        url = f"{base}/v1/models"
    elif mode == "auto" and upstream.type == "ollama":
        url = f"{base}/api/tags"
    elif upstream.type == "ollama":
        url = f"{base}/v1/models"
    else:
        url = f"{base}/models"
    if upstream.api_key and upstream.type != "anthropic":
        headers["authorization"] = f"Bearer {upstream.api_key}"
    headers.update(upstream.headers)
    return url, headers


def _same(a: Upstream, b: Upstream) -> bool:
    """Equal apart from the ``paused`` flag (which health doesn't care about)."""
    return a.model_copy(update={"paused": False}) == b.model_copy(update={"paused": False})


class HealthMonitor:
    def __init__(
        self,
        upstreams: dict[str, Upstream],
        clients: dict[str, httpx.AsyncClient],
        on_change: Callable[[], None] = lambda: None,
        metrics: Metrics | None = None,
    ) -> None:
        self._upstreams = upstreams
        self._clients = clients
        self._on_change = on_change
        self._metrics = metrics
        self.health: dict[str, UpstreamHealth] = {
            name: UpstreamHealth(UNKNOWN if probe_request(up) is not None else HEALTHY)
            for name, up in upstreams.items()
        }
        self._wake: dict[str, asyncio.Event] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._running = False
        self._half_open: dict[str, asyncio.TimerHandle] = {}

    # ------------------------------------------------------------------ queries

    def state(self, name: str) -> str:
        return self.health[name].state

    def is_healthy(self, name: str) -> bool:
        h = self.health.get(name)
        return h is not None and h.state == HEALTHY

    # ------------------------------------------------------------- transitions

    def _set_state(self, name: str, state: str, reason: str | None = None) -> None:
        h = self.health[name]
        if h.state == state:
            return
        previous, h.state, h.last_change = h.state, state, time.time()
        level = logging.WARNING if state == UNHEALTHY else logging.INFO
        log.log(
            level,
            "upstream %s is now %s (was %s)%s",
            name,
            state,
            previous,
            f": {reason}" if reason else "",
        )
        if state == UNHEALTHY:
            self._ensure_recovery(name)
            # Don't sit out the rest of a healthy-era interval before trying to recover.
            if (event := self._wake.get(name)) is not None:
                event.set()
        self._on_change()

    def record_probe(self, name: str, ok: bool, error: str | None = None) -> None:
        """Outcome of an active probe."""
        h = self.health.get(name)
        if h is None:  # the upstream was removed by a reload meanwhile
            return
        if self._metrics is not None:
            result = "ok" if ok else "failed"
            self._metrics.inc(
                "attorouter_upstream_probes_total", {"upstream": name, "result": result}
            )
        up = self._upstreams[name].health
        h.last_probe = time.time()
        if ok:
            h.consecutive_failures = 0
            h.consecutive_successes += 1
            h.last_error = None
            if h.state == UNKNOWN or (
                h.state == UNHEALTHY and h.consecutive_successes >= up.recovery_threshold
            ):
                self._set_state(name, HEALTHY)
        else:
            h.consecutive_successes = 0
            h.consecutive_failures += 1
            h.last_error = error
            log.warning(
                "upstream %s probe failed (%d/%d): %s",
                name,
                h.consecutive_failures,
                up.failure_threshold,
                error,
            )
            if h.state == UNKNOWN or (
                h.state == HEALTHY and h.consecutive_failures >= up.failure_threshold
            ):
                self._set_state(name, UNHEALTHY, error)

    def record_request(self, name: str, ok: bool, error: str | None = None) -> None:
        """Outcome of a real request (passive check). Only failures can demote an upstream;
        only probes (or the half-open timer when probing is off) can promote it."""
        h = self.health.get(name)
        if h is None:  # the upstream was removed by a reload meanwhile
            return
        up = self._upstreams[name].health
        if ok:
            if h.state == HEALTHY:
                h.consecutive_failures = 0
            return
        # A late failure from an in-flight request must not wipe a probe recovery streak.
        if h.state != UNHEALTHY:
            h.consecutive_successes = 0
        h.consecutive_failures += 1
        h.last_error = error
        if h.state == HEALTHY and h.consecutive_failures >= up.failure_threshold:
            self._set_state(name, UNHEALTHY, error)

    def _ensure_recovery(self, name: str) -> None:
        """Arm a cool-down retry when probing is off; active probes promote on their own."""
        if self.health[name].state != UNHEALTHY:
            return
        if probe_request(self._upstreams[name]) is not None:
            return
        if name in self._half_open:
            return
        self._schedule_half_open(name)

    def _schedule_half_open(self, name: str) -> None:
        """With probing off nothing would ever bring an unhealthy upstream back, so after
        ``interval`` let traffic try it again; one more failure trips it straight back."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # pragma: no cover - only without an event loop
            return
        if (previous := self._half_open.pop(name, None)) is not None:
            previous.cancel()
        self._half_open[name] = loop.call_later(
            self._upstreams[name].health.interval, self._half_open_now, name
        )

    def _half_open_now(self, name: str) -> None:
        self._half_open.pop(name, None)
        h = self.health[name]
        if h.state == UNHEALTHY:
            h.consecutive_failures = max(0, self._upstreams[name].health.failure_threshold - 1)
            self._set_state(name, HEALTHY, "retrying after the cool-down")

    def reset(self, name: str) -> None:
        """Forget what we knew (an upstream was just resumed): it must pass a fresh probe."""
        if name not in self.health or probe_request(self._upstreams[name]) is None:
            return
        h = self.health[name]
        h.consecutive_failures = h.consecutive_successes = 0
        self._set_state(name, UNKNOWN, "resumed")
        if (event := self._wake.get(name)) is not None:
            event.set()  # probe now instead of waiting out the interval

    # ------------------------------------------------------------------- probing

    async def probe_once(self, name: str) -> None:
        request = probe_request(self._upstreams[name])
        if request is None:
            return
        url, headers = request
        upstream = self._upstreams[name]
        timeout = httpx.Timeout(
            connect=upstream.timeout.connect, read=PROBE_READ_TIMEOUT, write=5.0, pool=5.0
        )
        try:
            response = await self._clients[name].get(url, headers=headers, timeout=timeout)
        except httpx.TimeoutException as exc:
            self.record_probe(name, False, _probe_error("probe timed out", url, exc, timeout))
        except httpx.HTTPError as exc:
            self.record_probe(name, False, _probe_error("probe failed", url, exc, timeout))
        else:
            ok = response.is_success
            error = None if ok else f"probe got HTTP {response.status_code} from {url}"
            self.record_probe(name, ok, error)

    async def _loop(self, name: str) -> None:
        interval = self._upstreams[name].health.interval
        wake = self._wake[name]
        while True:
            await self.probe_once(name)
            wake.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(wake.wait(), interval)

    def _start_probe(self, name: str) -> None:
        if probe_request(self._upstreams[name]) is None or name in self._tasks:
            return
        self._wake[name] = asyncio.Event()
        self._tasks[name] = asyncio.create_task(self._loop(name), name=f"probe-{name}")

    def _stop_probe(self, name: str) -> None:
        task = self._tasks.pop(name, None)
        if task is not None:
            task.cancel()
        self._wake.pop(name, None)
        if (timer := self._half_open.pop(name, None)) is not None:
            timer.cancel()

    def start(self) -> None:
        self._running = True
        for name in self._upstreams:
            self._start_probe(name)

    def reconfigure(
        self, upstreams: dict[str, Upstream], clients: dict[str, httpx.AsyncClient]
    ) -> None:
        """Adopt a new set of upstreams. State carries over by name; an upstream whose
        settings changed gets a fresh probe loop (and a clean slate if it now points
        somewhere else)."""
        old = self._upstreams
        self._upstreams, self._clients = upstreams, clients
        for name in [n for n in self.health if n not in upstreams]:
            self._stop_probe(name)
            del self.health[name]
        for name, upstream in upstreams.items():
            has_probe = probe_request(upstream) is not None
            if name not in self.health:
                self.health[name] = UpstreamHealth(UNKNOWN if has_probe else HEALTHY)
                if self._running:
                    self._start_probe(name)
                continue
            before = old.get(name)
            if before is None or _same(before, upstream):
                continue
            self._stop_probe(name)
            h = self.health[name]
            moved = (before.type, before.base_url, before.api_key) != (
                upstream.type,
                upstream.base_url,
                upstream.api_key,
            )
            if not has_probe:
                if h.state == UNKNOWN:
                    self._set_state(name, HEALTHY)
            elif moved:
                h.consecutive_failures = h.consecutive_successes = 0
                self._set_state(name, UNKNOWN, "its address changed")
            if self._running:
                self._start_probe(name)
            # ``_stop_probe`` cancels any cool-down; re-arm so probe:none can't stay stuck
            self._ensure_recovery(name)

    async def stop(self) -> None:
        for timer in self._half_open.values():
            timer.cancel()
        self._half_open.clear()
        self._running = False
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._tasks.clear()
