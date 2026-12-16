"""Session pins: which member last served a session. Advisory and in memory only."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable

MAX_PINS = 10_000


class SessionPins:
    def __init__(self, clock: Callable[[], float] = time.monotonic, max_entries: int = MAX_PINS):
        self._clock = clock
        self._max = max_entries
        # (router, group, session) -> (upstream, last_seen)
        self._pins: OrderedDict[tuple[str, str, str], tuple[str, float]] = OrderedDict()

    def get(self, router: str, group: str, session: str, ttl: float) -> str | None:
        key = (router, group, session)
        entry = self._pins.get(key)
        if entry is None:
            return None
        upstream, seen = entry
        if self._clock() - seen > ttl:
            del self._pins[key]
            return None
        return upstream

    def put(self, router: str, group: str, session: str, upstream: str) -> None:
        key = (router, group, session)
        self._pins[key] = (upstream, self._clock())
        self._pins.move_to_end(key)
        while len(self._pins) > self._max:
            self._pins.popitem(last=False)  # forget the least recently used

    def __len__(self) -> int:
        return len(self._pins)

    def entries(self) -> list[tuple[str, str, str, str, float]]:
        """(router, group, session, upstream, seconds since last seen), newest first."""
        now = self._clock()
        return [
            (router, group, session, upstream, now - seen)
            for (router, group, session), (upstream, seen) in reversed(self._pins.items())
        ]
