"""The runtime view of a loaded config: lookups, upstream HTTP clients, health, scheduling."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

import httpx
from watchfiles import awatch

from .. import __version__
from ..config import ConfigError, LoadedConfig, file_name, load_config, runtime_problems
from ..config.schema import CONFIG_FILES, AccessKey, ModelGroup, Upstream
from .budget import BufferBudget
from .capabilities import (
    CapabilityPoller,
    CapabilityStore,
    Caps,
    guaranteed,
    lacking,
    superset,
)
from .contexts import ContextPoller, ContextWindows, ModelWindow, input_room
from .health import HealthMonitor
from .loaded import LoadedModels, LoadedPoller
from .metrics import Gauge, Metrics
from .monitor import Monitor
from .ratelimit import RateLimiter
from .responses import ResponsePins
from .scheduler import Scheduler, Waiter
from .stats import StatsStore
from .tokens import Tokenizers
from .types import Target

log = logging.getLogger("attorouter")

WATCH_DEBOUNCE_MS = 300
PINS_FLUSH_INTERVAL = 5.0


#: admin settings that take effect on reload; the rest of ``admin`` needs a restart
#: the ``reason`` label of attorouter_upstream_failures_total
FAILURE_REASONS = (
    "timeout",
    "unreachable",
    "removed",
    "http_4xx",
    "http_5xx",
    "http_429",
    "stream_stalled",
    "stream_failed",
)
LIVE_ADMIN_FIELDS = ("allow_config_edit", "config_backups", "metrics", "key_prefix")


class ReloadResult(NamedTuple):
    #: upstream name -> new paused value, for upstreams whose flag changed
    pause_changes: dict[str, bool]
    #: top-level config sections that differ from the running config but can't be applied live
    needs_restart: list[str]
    #: sections that changed and were applied (upstreams, routers, models, keys, ...)
    applied: list[str] = []  # noqa: RUF012 (never mutated)


def check_candidate(new: LoadedConfig) -> list[str]:
    """Everything that could stop ``new`` from being applied, found without applying it:
    runtime checks (tokenizer files) and a dry-run build of the routing tables."""
    problems = list(runtime_problems(new.config, new.resolve_path))
    try:
        Scheduler(new.config, lambda name: True)
    except Exception as exc:  # a config the schema accepted but routing can't be built from
        problems.append(f"cannot build the routing tables: {exc}")
    return problems


class Runtime:
    def __init__(self, loaded: LoadedConfig) -> None:
        cfg = loaded.config
        self.loaded = loaded
        self.config = cfg
        self.upstreams: dict[str, Upstream] = {u.name: u for u in cfg.upstreams}
        self.groups: dict[str, ModelGroup] = {g.name: g for g in cfg.models}
        self.keys: list[AccessKey] = cfg.keys
        self.limiter = RateLimiter()
        self.limiter.configure(self.keys)
        self.clients: dict[str, httpx.AsyncClient] = {
            u.name: self._new_client() for u in cfg.upstreams
        }
        self.tokenizers = Tokenizers(loaded.resolve_path)
        self.paused: set[str] = {u.name for u in cfg.upstreams if u.paused}
        self.last_reload_problems: list[str] = []
        self.metrics = Metrics()
        self.reload_ok = True
        self._retired: set[asyncio.Task[None]] = set()
        self.scheduler = Scheduler(cfg, self.is_available)
        self.health = HealthMonitor(
            self.upstreams, self.clients, self._health_changed, self.metrics
        )
        self.loaded_models = LoadedModels()
        self.scheduler.loaded = self.loaded_models
        self.loaded_poller = LoadedPoller(self.loaded_models, self._publish_upstream)
        self.loaded_poller.reconfigure(self.upstreams, self.clients)
        self.buffer_budget = BufferBudget()
        self.context_windows = ContextWindows()
        self.scheduler.contexts = self.context_windows
        self.context_poller = ContextPoller(self.context_windows, self._context_changed)
        self.context_poller.reconfigure(self.upstreams, self.clients)
        self.capability_store = CapabilityStore()
        self.scheduler.capabilities = self.capability_store
        self.capability_poller = CapabilityPoller(self.capability_store, self._context_changed)
        self.capability_poller.reconfigure(self.upstreams, self.clients, self._models_by_upstream())
        self.monitor = Monitor(self.upstream_views)
        self.seed_metrics()
        self.scheduler.on_slots = self._publish_upstream
        self.scheduler.on_queue = self._refresh_queue
        self.stats: StatsStore | None = self._make_stats(loaded)
        self.response_pins = self._make_pins(loaded)
        self._pins_task: asyncio.Task[None] | None = None
        self._watcher: asyncio.Task[None] | None = None
        self._stats_task: asyncio.Task[None] | None = None
        self._started = False

    def _make_pins(self, loaded: LoadedConfig) -> ResponsePins:
        cfg = loaded.config
        path = None
        if cfg.server.state_dir is not None:
            path = loaded.resolve_path(cfg.server.state_dir) / cfg.response_pins.file
        return ResponsePins(
            ttl=cfg.response_pins.ttl, max_entries=cfg.response_pins.max_entries, path=path
        )

    def _make_stats(self, loaded: LoadedConfig) -> StatsStore | None:
        cfg = loaded.config
        if not cfg.stats.enabled:
            return None
        path = None
        if cfg.server.state_dir is not None:
            path = loaded.resolve_path(cfg.server.state_dir) / cfg.stats.file
        tiers = [(tier.bucket, tier.retention) for tier in cfg.stats.tiers]
        return StatsStore(tiers=tiers, path=path)

    # ---------------------------------------------------------------- monitoring

    def upstream_view(self, name: str) -> dict[str, Any]:
        upstream = self.upstreams[name]
        health = self.health.health[name]
        queued_for = sum(
            1 for w in self.scheduler.waiting() if any(m.upstream == name for m in w.group.members)
        )
        return {
            "name": name,
            "protocol": upstream.type,  # not "type": events use that key for their own kind
            "state": self.state_of(name),
            "paused": name in self.paused,
            "health": health.state,
            "max_concurrent": upstream.max_concurrent,
            "in_flight": self.scheduler.in_flight[name],
            "queued_for": queued_for,
            "consecutive_failures": health.consecutive_failures,
            "last_error": health.last_error,
            "last_probe": health.last_probe,
            "last_change": health.last_change,
            "loaded": self.loaded_models.models(name) if self.loaded_models.known(name) else None,
            "context": self.context_windows.get(name),  # discovered (context: auto), else None
            "max_input": (
                input_room(self.context_windows.get(name), None, self._reserved_display(name))
                if self.context_windows.get(name) is not None
                else None
            ),
            "max_input_calculated": self.context_windows.get(name) is not None,
            "loaded_models": self._loaded_windows(name),
        }

    def _models_by_upstream(self) -> dict[str, list[str]]:
        """The model names each upstream is asked for (what its capabilities are looked up by)."""
        found: dict[str, set[str]] = {}
        for group in self.groups.values():
            for member in group.members:
                if member.capabilities is None and member.model:
                    found.setdefault(member.upstream, set()).add(member.model)
        return {name: sorted(models) for name, models in found.items()}

    def group_capabilities(self, group: ModelGroup) -> dict[str, list[str]]:
        """What to tell clients a model group can do.

        ``capabilities`` is everything at least one member is known to do: the router steers a
        request that needs one to a member that has it, so the group can honour it.
        ``guaranteed`` is what any member can do, i.e. what works whichever one is picked.
        ``unsupported`` is what no member can do."""
        caps = [self.scheduler.caps_of(t) for t in self.scheduler.candidates(group)]
        return {
            "capabilities": sorted(superset(caps)),
            "guaranteed": sorted(guaranteed(caps)),
            "unsupported": sorted(lacking(caps)),
        }

    def member_capabilities(self, target: Target) -> Caps:
        return self.scheduler.caps_of(target)

    def group_context(self, group: ModelGroup) -> int | None:
        """The context window to tell clients a model group has: the largest of its members'.

        The router steers a request to a member it fits in, so the largest is the real limit.
        A member whose window is unknown is never filtered, so with one of those there is no
        limit to report."""
        windows = [self.scheduler.context_of(t) for t in self.scheduler.candidates(group)]
        known = [w for w in windows if w is not None]
        return max(known) if windows and len(known) == len(windows) else None

    def group_input(self, group: ModelGroup, reserved: int) -> int | None:
        """Largest input room across members (``max_input``, else total minus ``reserved``)."""
        rooms = [self.scheduler.input_of(t, reserved) for t in self.scheduler.candidates(group)]
        known = [r for r in rooms if r is not None]
        return max(known) if rooms and len(known) == len(rooms) else None

    def _reserved_display(self, name: str) -> int:
        """Tokens to reserve when calculating a displayed max-input for this upstream."""
        values = [
            router.context_check.default_output
            for router in self.config.routers.values()
            if any(name in tier.upstreams for tier in router.tiers)
        ]
        return min(values) if values else 1024

    def _loaded_windows(self, name: str) -> list[dict[str, Any]] | None:
        """Every loaded model with total and max-input (calculated when the server omits it)."""
        upstream = self.upstreams[name]
        if upstream.type == "ollama":
            raw = self.loaded_models.windows(name) if self.loaded_models.known(name) else None
            found = (
                None
                if raw is None
                else {model: ModelWindow(total=total) for model, total in raw.items()}
            )
        else:
            found = self.context_windows.loaded(name)
        if found is None:
            return None
        reserved = self._reserved_display(name)
        out: list[dict[str, Any]] = []
        for model, window in found.items():
            total = window.total
            calculated = window.max_input is None and window.total is not None
            room = input_room(window.total, window.max_input, reserved)
            out.append(
                {
                    "model": model,
                    "context": total,  # total max (compat with older monitor clients)
                    "total": total,
                    "max_input": room,
                    "max_input_calculated": bool(calculated and room is not None),
                }
            )
        return out

    def upstream_views(self) -> list[dict[str, Any]]:
        return [self.upstream_view(name) for name in self.upstreams]

    def _publish_upstream(self, name: str) -> None:
        if self.monitor.subscribers and name in self.upstreams:
            view = self.upstream_view(name)
            self.monitor.publish({"type": "upstream.update", **view})

    def _publish_all_upstreams(self) -> None:
        for name in self.upstreams:
            self._publish_upstream(name)

    def _health_changed(self) -> None:
        self.context_poller.nudge()  # an upstream that just came back may have new settings
        self.capability_poller.nudge()
        self._publish_all_upstreams()
        self.scheduler.dispatch()

    def _context_changed(self, name: str) -> None:
        self._publish_upstream(name)
        self.scheduler.dispatch()  # a bigger window may free a queued request

    def _refresh_queue(self, waiting: list[Waiter]) -> None:
        """Tell each queued request where it stands (position within its router's queue)."""
        seen: dict[str, int] = {}
        for waiter in waiting:
            trace = waiter.trace
            seen[waiter.router_name] = position = seen.get(waiter.router_name, 0) + 1
            if trace is None or trace.done:
                continue
            if waiter.reason == "unavailable":
                status = "waiting for an available upstream"
            elif waiter.reason == "key_limit":
                status = f"waiting for this key's concurrency limit (position {position})"
            else:
                status = f'waiting for router "{waiter.router_name}" (position {position})'
            if trace.queue_pos != position or trace.status != status or trace.state != "queued":
                fields: dict[str, object] = {"queue_pos": position}
                if trace.queued_since is None:
                    fields["queued_since"] = time.time()
                self.monitor.update(trace, "queued", status, **fields)
        if self.monitor.subscribers:
            self._publish_all_upstreams()

    # --------------------------------------------------------------------- metrics

    def seed_metrics(self) -> None:
        """Report every series the config can ever produce at 0, so none is missing until it is
        first used. Label values are all config names, so this is as bounded as the config."""
        zero, zero_histogram = self.metrics.zero, self.metrics.zero_histogram
        for name in self.upstreams:
            for result in ("ok", "failed"):
                zero("attorouter_upstream_probes_total", {"upstream": name, "result": result})
        for key in self.keys:
            for which in ("tokens_per_minute", "tokens_per_day", "requests_per_minute"):
                if key.rate_limit is not None and getattr(key.rate_limit, which) is not None:
                    zero("attorouter_rate_limited_total", {"key": key.name, "limit": which})
        for group in self.groups.values():
            upstreams = [m.upstream for m in group.members]
            zero_histogram("attorouter_queue_wait_seconds", {"model": group.name})
            for upstream in upstreams:
                labels = {"model": group.name, "upstream": upstream}
                zero_histogram("attorouter_request_duration_seconds", labels)
                zero_histogram("attorouter_time_to_first_token_seconds", labels)
                for reason in FAILURE_REASONS:
                    zero("attorouter_upstream_failures_total", {**labels, "reason": reason})
            for key in self.keys:
                if key.models is not None and group.name not in key.models:
                    continue  # that key can't reach the group
                who = {"key": key.name, "model": group.name, "router": group.router}
                for outcome in ("rejected", "cancelled"):  # before any upstream was chosen
                    zero("attorouter_requests_total", {**who, "upstream": "", "outcome": outcome})
                for upstream in upstreams:
                    who_up = {**who, "upstream": upstream}
                    for outcome in ("ok", "failed", "cancelled"):
                        zero("attorouter_requests_total", {**who_up, "outcome": outcome})
                    for kind in ("prompt", "completion", "cached"):
                        zero("attorouter_tokens_total", {**who_up, "type": kind})
                    zero("attorouter_estimated_requests_total", who_up)

    def gauges(self) -> list[Gauge]:
        """Point-in-time values for /metrics, read straight from live state."""
        per_upstream = list(self.upstreams)
        views = {name: self.upstream_view(name) for name in per_upstream}

        def by_upstream(value: Any) -> list[tuple[dict[str, str], float]]:
            return [({"upstream": name}, value(views[name])) for name in per_upstream]

        return [
            ("attorouter_info", "Build information.", [({"version": __version__}, 1)]),
            (
                "attorouter_queue_depth",
                "Requests waiting for a slot, by router.",
                [({"router": r}, self.scheduler.queue_depth(r)) for r in self.config.routers],
            ),
            (
                "attorouter_upstream_in_flight",
                "Requests currently holding a slot.",
                by_upstream(lambda v: v["in_flight"]),
            ),
            (
                "attorouter_upstream_max_concurrent",
                "Configured slots.",
                by_upstream(lambda v: v["max_concurrent"]),
            ),
            (
                "attorouter_upstream_up",
                "1 when the upstream is healthy and not paused.",
                by_upstream(lambda v: int(v["state"] == "healthy")),
            ),
            (
                "attorouter_upstream_paused",
                "1 when the upstream is paused (or draining).",
                by_upstream(lambda v: int(v["paused"])),
            ),
            (
                "attorouter_session_pins",
                "Session affinity pins currently remembered.",
                [({}, len(self.scheduler.pins))],
            ),
            (
                "attorouter_config_reload_ok",
                "1 when the last config reload (or startup) succeeded.",
                [({}, int(self.reload_ok))],
            ),
        ]

    # ---------------------------------------------------------------- availability

    def is_available(self, upstream: str) -> bool:
        """Healthy and not paused."""
        return upstream not in self.paused and self.health.is_healthy(upstream)

    def state_of(self, upstream: str) -> str:
        """``healthy | unhealthy | unknown | paused | draining``."""
        if upstream in self.paused:
            return "draining" if self.scheduler.in_flight[upstream] > 0 else "paused"
        return self.health.state(upstream)

    def candidates(self, group: ModelGroup) -> list[Target]:
        return self.scheduler.candidates(group)

    # ---------------------------------------------------------------- hot reload

    def apply_reload(self, new: LoadedConfig) -> ReloadResult:
        """Swap in a new config snapshot.

        Upstreams, routers, model groups, keys, adapter settings and the live admin flags
        apply immediately: queued requests are re-bound, slot counts and health carry over by
        name, and requests already running finish on the snapshot they started with. Listener
        addresses, ``server`` and ``stats`` need a restart; they are reported, and the running
        values stay in force.
        """
        old_dump = self.config.model_dump(mode="json")
        new_dump = new.config.model_dump(mode="json")
        applied = sorted(
            key
            for key in ("upstreams", "routers", "models", "keys", "adapters")
            if old_dump[key] != new_dump[key]
        )
        needs_restart = [
            key for key in ("server", "stats", "response_pins") if old_dump[key] != new_dump[key]
        ]
        for dump in (old_dump, new_dump):
            for field in LIVE_ADMIN_FIELDS:
                dump["admin"].pop(field, None)
        if old_dump["admin"] != new_dump["admin"]:
            needs_restart.append("admin")
        if any(
            self.config.admin.model_dump()[f] != new.config.admin.model_dump()[f]
            for f in LIVE_ADMIN_FIELDS
        ):
            applied.append("admin")

        # What needs a restart keeps its running value; everything else comes from ``new``.
        effective = new.config.model_copy(
            update={
                "server": self.config.server,
                "stats": self.config.stats,
                "response_pins": self.config.response_pins,
                "admin": self.config.admin.model_copy(
                    update={f: getattr(new.config.admin, f) for f in LIVE_ADMIN_FIELDS}
                ),
            }
        )
        old_paused = self.paused
        self._install(replace(new, config=effective))
        changes = {
            name: name in self.paused
            for name in self.upstreams
            if (name in old_paused) != (name in self.paused)
        }
        for name, paused in changes.items():
            if paused:
                log.info("upstream %s paused", name)
            else:
                self.health.reset(name)  # it must pass a fresh probe before taking work
                log.info("upstream %s resumed", name)
        if applied or changes:
            for sub in self.monitor.subscribers:
                sub.resync = True  # upstreams may have come or gone: start from a snapshot
            self._publish_all_upstreams()
            self.scheduler.dispatch()
        return ReloadResult(changes, needs_restart, applied)

    def _install(self, new: LoadedConfig) -> None:
        """Make ``new`` the running snapshot (state is rebuilt, never mutated in place)."""
        cfg = new.config
        old_upstreams = self.upstreams
        old_clients = self.clients
        self.upstreams = {u.name: u for u in cfg.upstreams}
        # A client is only a connection pool (URLs and timeouts are per request), so an
        # upstream keeps its client across reloads; only removed upstreams give theirs up.
        self.clients = {
            name: old_clients.get(name) or self._new_client() for name in self.upstreams
        }
        for name, client in old_clients.items():
            if name not in self.clients:
                self._retire(client, old_upstreams[name])
        self.loaded, self.config = new, cfg
        self.groups = {g.name: g for g in cfg.models}
        self.keys = cfg.keys
        self.limiter.configure(self.keys)
        self.paused = {u.name for u in cfg.upstreams if u.paused}
        self.scheduler.reconfigure(cfg)
        self.health.reconfigure(self.upstreams, self.clients)
        self.loaded_poller.reconfigure(self.upstreams, self.clients)
        self.context_poller.reconfigure(self.upstreams, self.clients)
        self.capability_poller.reconfigure(self.upstreams, self.clients, self._models_by_upstream())
        self.seed_metrics()

    def _new_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            headers={"user-agent": f"attorouter/{__version__}"},
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=20),
        )

    def _retire(self, client: httpx.AsyncClient, upstream: Upstream) -> None:
        """Close a replaced client once anything still using it must have finished (every
        response ends within ``timeout.total``)."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:  # no loop (sync tests): nothing can be using it
            return

        async def close_later() -> None:
            await asyncio.sleep(upstream.timeout.total + 10)
            await client.aclose()

        task = asyncio.create_task(close_later(), name="retire-client")
        self._retired.add(task)
        task.add_done_callback(self._retired.discard)

    def reload_from_file(self) -> ReloadResult:
        """Re-read the config directory and apply it. Raises ConfigError (and changes nothing)."""
        directory = self.loaded.directory
        if directory is None:
            raise ConfigError(["the config was not loaded from a directory"])
        new = load_config(directory)
        if problems := check_candidate(new):
            raise ConfigError(problems)
        return self.apply_reload(new)

    def _reload_and_report(self) -> None:
        try:
            result = self.reload_from_file()
        except ConfigError as exc:
            self.last_reload_problems = exc.problems
            self.reload_ok = False
            self.monitor.publish(
                {"type": "config.reloaded", "ok": False, "error": "; ".join(exc.problems)}
            )
            log.error(
                "config reload rejected, keeping the running config: %s", "; ".join(exc.problems)
            )
            return
        self.last_reload_problems = []
        self.reload_ok = True
        self.monitor.publish({"type": "config.reloaded", "ok": True, "error": None})
        if result.applied or result.pause_changes:
            log.info("config reloaded (applied: %s)", ", ".join(result.applied) or "paused only")
        if result.needs_restart:
            log.warning(
                "config changed in %s; those changes need a restart to take effect",
                ", ".join(result.needs_restart),
            )

    async def _watch(self, directory: Path) -> None:
        names = {file_name(section) for section in CONFIG_FILES}

        def only_config(_change: object, changed: str) -> bool:
            return Path(changed).name in names

        async for _ in awatch(directory, watch_filter=only_config, debounce=WATCH_DEBOUNCE_MS):
            self._reload_and_report()

    async def _flush_stats(self) -> None:
        assert self.stats is not None
        interval = self.config.stats.flush_interval
        while True:
            await asyncio.sleep(interval)
            await self.flush_stats()

    async def _flush_pins(self) -> None:
        while True:
            await asyncio.sleep(PINS_FLUSH_INTERVAL)
            await self.flush_pins()

    async def flush_pins(self) -> None:
        pins = self.response_pins
        if pins.path is None or not pins.dirty:
            return
        payload = pins.serialize()  # built on the loop, written off it
        if await asyncio.to_thread(pins.write, payload):
            pins.dirty = False

    async def flush_stats(self) -> None:
        stats = self.stats
        if stats is None or stats.path is None or not stats.dirty:
            return
        payload = stats.serialize()  # built on the loop, written off it
        if await asyncio.to_thread(stats.write, payload):
            stats.dirty = False

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        """Start background work (health probes, config watching). Needs a running loop."""
        if self._started:
            return
        self._started = True
        self.health.start()
        self.loaded_poller.start()
        self.context_poller.start()
        self.capability_poller.start()
        if self.loaded.directory is not None:
            self._watcher = asyncio.create_task(
                self._watch(self.loaded.directory), name="config-watch"
            )
        if self.response_pins.path is not None:
            self._pins_task = asyncio.create_task(self._flush_pins(), name="pins-flush")
        if self.stats is not None and self.stats.path is not None:
            self._stats_task = asyncio.create_task(self._flush_stats(), name="stats-flush")

    async def aclose(self) -> None:
        if self._watcher is not None:
            self._watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._watcher
            self._watcher = None
        if self._stats_task is not None:
            self._stats_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._stats_task
            self._stats_task = None
        if self._pins_task is not None:
            self._pins_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._pins_task
            self._pins_task = None
        if self._started:
            await self.flush_pins()
            await self.flush_stats()
        await self.health.stop()
        await self.loaded_poller.stop()
        await self.context_poller.stop()
        await self.capability_poller.stop()
        self._started = False
        for task in list(self._retired):
            task.cancel()
        for client in self.clients.values():
            await client.aclose()
