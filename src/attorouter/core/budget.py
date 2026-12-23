"""Request bodies held in memory, per router.

A router may hold ``queue.max_depth * max_request_size`` bytes of request bodies at once.
A hold is taken once the router is known and given back when the response is finished.
"""

from __future__ import annotations

from .errors import ProxyError


class BufferHold:
    def __init__(self, budget: BufferBudget, router: str, size: int) -> None:
        self._budget = budget
        self._router = router
        self._size = size
        self._held = True

    def release(self) -> None:
        if self._held:
            self._held = False
            self._budget._release(self._router, self._size)


class BufferBudget:
    def __init__(self) -> None:
        self._held: dict[str, int] = {}

    def held(self, router: str) -> int:
        return self._held.get(router, 0)

    def take(self, router: str, size: int, limit: int) -> BufferHold:
        held = self._held.get(router, 0)
        if held + size > limit:
            raise ProxyError(
                429,
                f"Router {router!r} is holding as many request bodies as it may "
                f"({limit} bytes); try again shortly.",
                type="rate_limit_error",
                code="request_buffer_full",
                headers={"retry-after": "5"},
            )
        self._held[router] = held + size
        return BufferHold(self, router, size)

    def _release(self, router: str, size: int) -> None:
        left = self._held.get(router, 0) - size
        if left > 0:
            self._held[router] = left
        else:
            self._held.pop(router, None)
