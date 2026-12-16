"""Per-key rate limits: requests per minute, tokens per minute, tokens per day.

Counts live in memory in coarse time buckets (a sliding window, not a stored log), so they
cost a few hundred integers per key and reset when the process restarts. Requests are counted
when they are admitted; tokens are charged when a request ends, so one request can overshoot
a token limit, and the key is refused from the next request on.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable

from ..config.schema import AccessKey, RateLimit
from .errors import ProxyError


class RateLimited(ProxyError):
    def __init__(self, message: str, limit: str, retry_after: int) -> None:
        super().__init__(
            429,
            message,
            type="rate_limit_error",
            code="rate_limit_exceeded",
            headers={"retry-after": str(retry_after)},
        )
        self.limit = limit


class Window:
    """A sliding total over ``span`` seconds, kept in buckets of ``step`` seconds."""

    def __init__(self, span: int, step: int) -> None:
        self.span, self.step = span, step
        self._buckets: dict[int, int] = {}

    @property
    def _count(self) -> int:
        return self.span // self.step

    def _prune(self, now: float) -> None:
        oldest = int(now // self.step) - self._count + 1
        for index in [i for i in self._buckets if i < oldest]:
            del self._buckets[index]

    def add(self, now: float, amount: int) -> None:
        index = int(now // self.step)
        self._buckets[index] = self._buckets.get(index, 0) + amount

    def total(self, now: float) -> int:
        self._prune(now)
        return sum(self._buckets.values())

    def retry_after(self, now: float, limit: int) -> int:
        """Whole seconds until the total has dropped below ``limit`` again."""
        self._prune(now)
        remaining = sum(self._buckets.values())
        for index in sorted(self._buckets):
            remaining -= self._buckets[index]
            if remaining < limit:
                return max(1, math.ceil((index + self._count) * self.step - now))
        return 1


#: limit name -> (window span seconds, bucket seconds, unit for messages)
WINDOWS = {
    "requests_per_minute": (60, 1, "requests per minute"),
    "tokens_per_minute": (60, 1, "tokens per minute"),
    "tokens_per_day": (86400, 60, "tokens per day"),
}


class RateLimiter:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._limits: dict[str, RateLimit] = {}
        self._windows: dict[str, dict[str, Window]] = {}

    def configure(self, keys: Iterable[AccessKey]) -> None:
        """Adopt the (possibly reloaded) keys; counts carry over for keys that remain."""
        self._limits = {k.name: k.rate_limit for k in keys if k.rate_limit is not None}
        self._windows = {
            name: {w: win for w, win in windows.items() if getattr(self._limits[name], w)}
            for name, windows in self._windows.items()
            if name in self._limits
        }

    def _window(self, name: str, which: str) -> Window:
        windows = self._windows.setdefault(name, {})
        if which not in windows:
            span, step, _ = WINDOWS[which]
            windows[which] = Window(span, step)
        return windows[which]

    def check(self, key: AccessKey) -> None:
        """Admit one request for ``key`` or raise :class:`RateLimited`."""
        limits = key.rate_limit
        if limits is None:
            return
        now = self._clock()
        for which in ("tokens_per_minute", "tokens_per_day", "requests_per_minute"):
            limit = getattr(limits, which)
            if limit is None:
                continue
            window = self._window(key.name, which)
            if window.total(now) >= limit:
                wait = window.retry_after(now, limit)
                raise RateLimited(
                    f"Rate limit reached for key {key.name!r}: {limit} {WINDOWS[which][2]}. "
                    f"Try again in {wait} seconds.",
                    which,
                    wait,
                )
        if limits.requests_per_minute is not None:
            self._window(key.name, "requests_per_minute").add(now, 1)

    def charge(self, name: str, tokens: int) -> None:
        """Count the tokens a finished request used against its key's token limits."""
        limits = self._limits.get(name)
        if limits is None or tokens <= 0:
            return
        now = self._clock()
        for which in ("tokens_per_minute", "tokens_per_day"):
            if getattr(limits, which) is not None:
                self._window(name, which).add(now, tokens)

    def usage(self, key: AccessKey) -> dict[str, dict[str, int]] | None:
        """``{limit name: {limit, used}}`` for the limits this key has."""
        if key.rate_limit is None:
            return None
        now = self._clock()
        out: dict[str, dict[str, int]] = {}
        for which in WINDOWS:
            limit = getattr(key.rate_limit, which)
            if limit is not None:
                out[which] = {"limit": limit, "used": self._window(key.name, which).total(now)}
        return out
