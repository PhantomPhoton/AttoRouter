"""The global scheduler: slots, a priority queue, and the router's tier rules.

One scheduler serves every router and model group, because upstream capacity is shared
between them. Everything here is synchronous event-loop code (no awaits between reading and
changing state), so there is no locking.
"""

from __future__ import annotations

import asyncio
import itertools
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..config.schema import Config, ModelGroup, Tier
from .affinity import SessionPins
from .capabilities import UNKNOWN, CapabilityStore, Caps, explicit
from .context import Assessment
from .contexts import ContextWindows, ModelWindow, input_room
from .errors import ProxyError
from .loaded import LoadedModels
from .loaded import normalize as normalize_model
from .slots import SlotAllocator
from .types import Target

RETRY_AFTER = "5"


class Lease:
    """An occupied upstream slot. Release it exactly when the upstream work is finished."""

    def __init__(self, scheduler: Scheduler, target: Target, owner: str) -> None:
        self._scheduler = scheduler
        self.target = target
        self.owner = owner
        self.released = False
        self.affinity = False  # was this placement decided by a session pin?
        self.slot: int | None = None  # llama.cpp slot to ask for (slot_pinning)
        self.slot_reused = False  # ... and whether it is the one this session used last

    def release(self) -> None:
        if self.released:
            return
        self.released = True
        self._scheduler._release(self)


@dataclass(eq=False)
class Waiter:
    seq: int
    group: ModelGroup
    router_name: str
    owner: str
    owner_limit: int | None
    priority: int
    assessment: Assessment
    exclude: frozenset[str]
    enqueued: float
    future: asyncio.Future[Lease]
    trace: Any = None  # the monitor's view of this request, if any
    session: str | None = None  # opaque session identity for affinity
    affinity: bool = False
    reason: str = "queued"  # why it is still waiting, for error messages and the monitor
    timers: list[asyncio.TimerHandle] = field(default_factory=list)


class Scheduler:
    def __init__(
        self,
        config: Config,
        is_available: Callable[[str], bool],
        *,
        rng: random.Random | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._is_available = is_available
        self._rng = rng or random.Random()
        self._clock = clock
        self._upstreams = {u.name: u for u in config.upstreams}
        self._seq = itertools.count()
        self._waiting: list[Waiter] = []
        self._round_robin: dict[tuple[str, int], int] = {}
        self.pins = SessionPins(clock)
        self.slots = SlotAllocator()
        self.loaded: LoadedModels | None = None  # set by the runtime when it polls Ollama
        self.contexts = ContextWindows()  # filled by the runtime for `context: auto` upstreams
        self.capabilities = CapabilityStore()  # filled by the runtime from Ollama / Anthropic
        self.in_flight: dict[str, int] = {u.name: 0 for u in config.upstreams}
        self.owner_in_flight: dict[str, int] = {}
        #: observers (the monitor): a slot count changed / the waiting list changed
        self.on_slots: Callable[[str], None] = lambda name: None
        self.on_queue: Callable[[list[Waiter]], None] = lambda waiting: None
        self._tiers: dict[str, list[list[Target]]] = {}
        for group in config.models:
            self._tiers[group.name] = self._group_tiers(group)

    # ------------------------------------------------------------------ views

    def _group_tiers(self, group: ModelGroup) -> list[list[Target]]:
        members = {m.upstream: m for m in group.members}
        return [
            [Target(self._upstreams[n], members[n]) for n in tier.upstreams if n in members]
            for tier in self._config.routers[group.router].tiers
        ]

    def context_of(self, target: Target) -> int | None:
        """The full context window for this member (config, else discovered); None if unknown."""
        window = self.window_of(target)
        return None if window is None else window.total

    def context_for(self, upstream: str, declared: int | None) -> int | None:
        return declared if declared is not None else self.contexts.get(upstream)

    def window_of(self, target: Target) -> ModelWindow | None:
        """Total / max-total / reported max-input for this member, or None when nothing is known."""
        name, declared = target.upstream.name, target.member.context
        per_model = self._per_model_window(target)
        if declared is not None:
            return ModelWindow(
                total=declared,
                max_total=per_model.max_total if per_model else None,
                max_input=per_model.max_input if per_model else None,
            )
        if per_model is not None and (
            per_model.total is not None or per_model.max_input is not None
        ):
            return per_model
        total = self.contexts.get(name)
        if total is None:
            return None
        if per_model is None:
            return ModelWindow(total=total)
        return ModelWindow(
            total=total, max_total=per_model.max_total, max_input=per_model.max_input
        )

    def input_of(self, target: Target, reserved: int) -> int | None:
        """Largest prompt that still leaves ``reserved`` tokens for the reply on this member."""
        window = self.window_of(target)
        if window is None:
            return None
        return input_room(window.total, window.max_input, reserved)

    def _per_model_window(self, target: Target) -> ModelWindow | None:
        """The window the server reported for this member's model, if we have one."""
        name, model = target.upstream.name, target.member.model
        if not model:
            return None
        if target.upstream.type == "ollama":
            if self.loaded is None or not self.loaded.known(name):
                return None
            found = self.loaded.windows(name).get(normalize_model(model))
            return ModelWindow(total=found)  # may be None total: known loaded, no window said
        loaded = self.contexts.loaded(name)
        return None if loaded is None else loaded.get(model)

    def caps_of(self, target: Target) -> Caps:
        """What this member can do: what the config says, else what the upstream reported, else
        nothing known."""
        member, name = target.member, target.upstream.name
        if member.capabilities is not None:
            return explicit(member.capabilities)
        found = self.capabilities.get(name, member.model or "")
        if found is not None:
            return found
        if target.upstream.type == "openai":
            # llama.cpp's /props describes the one model it runs, so it is only a member's
            # when the server isn't known to host several
            props = self.contexts.caps(name)
            loaded = self.contexts.loaded(name)
            if props is not None and (loaded is None or len(loaded) <= 1):
                return props
        return UNKNOWN

    def require(self, assessment: Assessment, group: ModelGroup, need: frozenset[str]) -> None:
        """Record what the request needs and which members can't (or surely can) provide it."""
        assessment.required = need
        if not need:
            return
        lacking: dict[str, frozenset[str]] = {}
        confirmed: set[str] = set()
        for target in self.candidates(group):
            caps = self.caps_of(target)
            missing = need & caps.no
            if missing:
                lacking[target.upstream.name] = missing
            elif need <= caps.yes:
                confirmed.add(target.upstream.name)
        assessment.lacking = lacking
        assessment.confirmed = frozenset(confirmed)

    def candidates(self, group: ModelGroup) -> list[Target]:
        """Every configured member in router order, ignoring health, pause and context."""
        return [t for tier in self._tiers[group.name] for t in tier]

    def waiting(self) -> list[Waiter]:
        return list(self._waiting)

    def queue_depth(self, router_name: str | None = None) -> int:
        if router_name is None:
            return len(self._waiting)
        return sum(1 for w in self._waiting if w.router_name == router_name)

    def retryable(self, group: ModelGroup, exclude: frozenset[str], assessment: Assessment) -> bool:
        """Is there any member left that a retry could go to (ignoring health and load)?"""
        return any(
            t.upstream.name not in exclude
            and assessment.fits(t.upstream.name, self.input_of(t, assessment.output))
            for t in self.candidates(group)
        )

    # ------------------------------------------------------------- reconfiguring

    def reconfigure(self, config: Config) -> None:
        """Swap in a new config snapshot. Slot counts, session pins and queued requests carry
        over: a queued request is re-bound to its model's new definition, or failed if the
        model no longer exists. Held leases keep the snapshot they were granted under."""
        self._config = config
        self._upstreams = {u.name: u for u in config.upstreams}
        for name in self._upstreams:
            self.in_flight.setdefault(name, 0)
        for name in [n for n, count in self.in_flight.items() if count == 0]:
            if name not in self._upstreams:
                del self.in_flight[name]
        groups = {g.name: g for g in config.models}
        self._tiers = {g.name: self._group_tiers(g) for g in config.models}
        self._round_robin.clear()
        for waiter in list(self._waiting):
            group = groups.get(waiter.group.name)
            if group is not None:
                waiter.group, waiter.router_name = group, group.router
                continue
            self._forget(waiter)
            if not waiter.future.done():
                waiter.future.set_exception(
                    ProxyError(
                        503,
                        f"Model {waiter.group.name!r} was removed from the configuration "
                        "while this request was waiting.",
                        type="api_error",
                        code="model_removed",
                    )
                )
        self.on_queue(self._waiting)
        self.dispatch()

    # --------------------------------------------------------------- submitting

    def submit(
        self,
        group: ModelGroup,
        *,
        owner: str,
        owner_limit: int | None,
        priority: int,
        assessment: Assessment,
        exclude: frozenset[str] = frozenset(),
        trace: Any = None,
        session: str | None = None,
    ) -> Waiter:
        router = self._config.routers[group.router]
        if self.queue_depth(group.router) >= router.queue.max_depth:
            raise ProxyError(
                429,
                f"Too many requests are waiting for model {group.name!r}; try again shortly.",
                type="rate_limit_error",
                code="queue_full",
                headers={"retry-after": RETRY_AFTER},
            )
        loop = asyncio.get_running_loop()
        waiter = Waiter(
            seq=next(self._seq),
            group=group,
            router_name=group.router,
            owner=owner,
            owner_limit=owner_limit,
            priority=priority,
            assessment=assessment,
            exclude=exclude,
            enqueued=self._clock(),
            future=loop.create_future(),
            trace=trace,
            session=session,
        )
        self._waiting.append(waiter)
        self._waiting.sort(key=lambda w: (-w.priority, w.seq))
        if router.queue.max_wait > 0:  # 0 = wait for the client or a free member
            waiter.timers.append(loop.call_later(router.queue.max_wait, self._expire, waiter))
        for tier in router.tiers:
            if "busy" in tier.fall_through and tier.busy_wait > 0:
                waiter.timers.append(loop.call_later(tier.busy_wait + 0.005, self.dispatch))
        if session is not None and router.session_affinity.enabled:
            hold = router.session_affinity.busy_wait
            waiter.timers.append(loop.call_later(hold + 0.005, self.dispatch))
        self.dispatch()
        self.on_queue(self._waiting)
        return waiter

    async def acquire(self, waiter: Waiter) -> Lease:
        """Wait for a placement. Cancelling the caller withdraws the request cleanly."""
        try:
            return await waiter.future
        except asyncio.CancelledError:
            self.cancel(waiter)
            raise

    def cancel(self, waiter: Waiter) -> None:
        """Withdraw a waiting request, or give back a slot it was just granted."""
        self._forget(waiter)
        self.on_queue(self._waiting)
        future = waiter.future
        if future.done() and not future.cancelled() and future.exception() is None:
            future.result().release()
        elif not future.done():
            future.cancel()

    def _forget(self, waiter: Waiter) -> None:
        for timer in waiter.timers:
            timer.cancel()
        waiter.timers.clear()
        if waiter in self._waiting:
            self._waiting.remove(waiter)

    def _expire(self, waiter: Waiter) -> None:
        if waiter.future.done():
            return
        self._forget(waiter)
        self.on_queue(self._waiting)
        unavailable = waiter.reason == "unavailable"
        waiter.future.set_exception(
            ProxyError(
                503,
                (
                    f"No upstream is currently available for model {waiter.group.name!r}."
                    if unavailable
                    else f"Timed out waiting for a free upstream for model {waiter.group.name!r}."
                ),
                type="api_error",
                code="no_available_upstream" if unavailable else "queue_timeout",
                headers={"retry-after": RETRY_AFTER},
            )
        )

    # ----------------------------------------------------------------- dispatch

    def dispatch(self) -> None:
        """Place as many waiting requests as possible, highest priority first."""
        placed = False
        for waiter in list(self._waiting):
            if waiter.future.done():
                self._forget(waiter)
                placed = True
                continue
            lease = self._place(waiter)
            if lease is not None:
                self._forget(waiter)
                waiter.future.set_result(lease)
                placed = True
        if placed:
            self.on_queue(self._waiting)

    def _place(self, waiter: Waiter) -> Lease | None:
        if (
            waiter.owner_limit is not None
            and self.owner_in_flight.get(waiter.owner, 0) >= waiter.owner_limit
        ):
            waiter.reason = "key_limit"
            return None

        router = self._config.routers[waiter.router_name]
        affinity = router.session_affinity
        pinned_name = None
        if affinity.enabled and waiter.session is not None:
            pinned_name = self.pins.get(
                waiter.router_name, waiter.group.name, waiter.session, affinity.ttl
            )
        waited = self._clock() - waiter.enqueued
        waiter.reason = "unavailable"
        for index, (tier, targets) in enumerate(
            zip(router.tiers, self._tiers[waiter.group.name], strict=True)
        ):
            eligible = [t for t in targets if self._eligible(t, waiter)]
            if not eligible:
                continue
            free = [t for t in eligible if self._has_slot(t)]
            if free:
                chosen = None
                # Affinity only breaks ties inside the tier the router already settled on.
                pinned = next((t for t in eligible if t.upstream.name == pinned_name), None)
                if pinned is not None:
                    if pinned in free:
                        chosen, waiter.affinity = pinned, True
                    elif waited < affinity.busy_wait:
                        waiter.reason = "busy"  # hold for the pinned member's cache
                        return None
                if chosen is None:
                    chosen = self._select(
                        waiter.router_name,
                        tier,
                        index,
                        targets,
                        self.prefer_loaded(tier, self.prefer_capable(waiter.assessment, free)),
                    )
                return self._grant(chosen, waiter)
            waiter.reason = "busy"
            if "busy" in tier.fall_through and waited >= tier.busy_wait:
                continue
            return None
        return None

    def _eligible(self, target: Target, waiter: Waiter) -> bool:
        name = target.upstream.name
        return (
            name not in waiter.exclude
            and self._is_available(name)
            and waiter.assessment.fits(name, self.input_of(target, waiter.assessment.output))
        )

    def _has_slot(self, target: Target) -> bool:
        upstream = target.upstream
        return self.in_flight[upstream.name] < upstream.max_concurrent

    def _select(
        self,
        router_name: str,
        tier: Tier,
        index: int,
        targets: list[Target],
        free: list[Target],
    ) -> Target:
        if tier.select == "first":
            return free[0]
        if tier.select == "random":
            return self._rng.choice(free)
        if tier.select == "round_robin":
            key = (router_name, index)
            start = self._round_robin.get(key, 0) % len(targets)
            for offset in range(len(targets)):
                candidate = targets[(start + offset) % len(targets)]
                if candidate in free:
                    self._round_robin[key] = (start + offset + 1) % len(targets)
                    return candidate
            return free[0]  # unreachable: free is a subset of targets

        # least_busy: lowest in_flight / max_concurrent, ties broken randomly
        def load(t: Target) -> float:
            return self.in_flight[t.upstream.name] / t.upstream.max_concurrent

        best = min(load(t) for t in free)
        return self._rng.choice([t for t in free if load(t) == best])

    @staticmethod
    def prefer_capable(assessment: Assessment, free: list[Target]) -> list[Target]:
        """Among free members, those known to have what the request needs, if that narrows the
        choice: a member that merely might is a gamble. Applies whatever the router's ``select``
        is, since it is about whether the request will work, not about preference."""
        if not assessment.required:
            return free
        sure = [t for t in free if t.upstream.name in assessment.confirmed]
        return sure if sure and len(sure) < len(free) else free

    def prefer_loaded(self, tier: Tier, free: list[Target]) -> list[Target]:
        """Among free members, those whose Ollama upstream already has the model loaded, if that
        narrows the choice. ``select: first`` is an explicit preference order and is left alone."""
        if self.loaded is None or tier.select == "first":
            return free
        warm = [
            t
            for t in free
            if t.upstream.type == "ollama"
            and self.loaded.is_loaded(t.upstream.name, t.member.model)
        ]
        return warm if warm and len(warm) < len(free) else free

    def _grant(self, target: Target, waiter: Waiter) -> Lease:
        if self.loaded is not None and target.upstream.type == "ollama":
            self.loaded.note_used(target.upstream.name, target.member.model)
        self.in_flight[target.upstream.name] += 1
        self.owner_in_flight[waiter.owner] = self.owner_in_flight.get(waiter.owner, 0) + 1
        self._repin(target, waiter)
        self.on_slots(target.upstream.name)
        lease = Lease(self, target, waiter.owner)
        lease.affinity = waiter.affinity
        if target.upstream.slot_pinning:
            lease.slot, lease.slot_reused = self.slots.acquire(
                target.upstream.name, target.upstream.max_concurrent, waiter.session
            )
        return lease

    def _repin(self, target: Target, waiter: Waiter) -> None:
        affinity = self._config.routers[waiter.router_name].session_affinity
        if not affinity.enabled or waiter.session is None:
            return
        name, group = target.upstream.name, waiter.group.name
        current = self.pins.get(waiter.router_name, group, waiter.session, affinity.ttl)
        if affinity.repin or current is None or current == name:
            self.pins.put(waiter.router_name, group, waiter.session, name)

    def _release(self, lease: Lease) -> None:
        name = lease.target.upstream.name
        if lease.slot is not None:
            self.slots.release(name, lease.slot)
        self.in_flight[name] -= 1
        if self.in_flight[name] <= 0 and name not in self._upstreams:
            del self.in_flight[name]  # a removed upstream has finished draining
        remaining = self.owner_in_flight.get(lease.owner, 0) - 1
        if remaining > 0:
            self.owner_in_flight[lease.owner] = remaining
        else:
            self.owner_in_flight.pop(lease.owner, None)
        self.on_slots(lease.target.upstream.name)
        self.dispatch()
