"""Slot assignment for llama.cpp servers (``slot_pinning``).

llama-server keeps a separate prompt (KV) cache per slot and, left alone, picks a slot by prompt
similarity or least-recent use. A follow-up turn reuses its cache only if it lands on the slot
that holds it. When an upstream's ``max_concurrent`` equals the server's ``--parallel``, every
in-flight request here corresponds to one busy slot there, so AttoRouter can name the slot
(``id_slot``): a session gets the slot it used last when that is free, otherwise a slot that no
session owns, otherwise the least recently used one. Only counters and session hashes are kept.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field


@dataclass
class _Slots:
    count: int
    busy: set[int] = field(default_factory=set)
    owner: list[str | None] = field(default_factory=list)
    tick: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.owner = [None] * self.count
        self.tick = [0] * self.count


class SlotAllocator:
    def __init__(self) -> None:
        self._state: dict[str, _Slots] = {}
        self._ticks = itertools.count(1)

    def _slots(self, upstream: str, count: int) -> _Slots:
        state = self._state.get(upstream)
        if state is None or state.count != count:
            fresh = _Slots(count)
            if state is not None:  # the layout changed: what is running keeps its slot
                fresh.busy = {s for s in state.busy if s < count}
            state = self._state[upstream] = fresh
        return state

    def acquire(self, upstream: str, count: int, session: str | None) -> tuple[int | None, bool]:
        """A free slot for this session and whether it is the one the session used last.
        ``(None, False)`` if every slot is busy (let the server choose)."""
        state = self._slots(upstream, count)
        free = [i for i in range(count) if i not in state.busy]
        if not free:
            return None, False
        reused = False
        slot: int | None = None
        if session is not None:
            mine = [i for i in free if state.owner[i] == session]
            if mine:
                slot, reused = max(mine, key=lambda i: state.tick[i]), True
        if slot is None:
            slot = min(free, key=lambda i: (state.owner[i] is not None, state.tick[i]))
        state.busy.add(slot)
        state.owner[slot] = session
        state.tick[slot] = next(self._ticks)
        return slot, reused

    def release(self, upstream: str, slot: int) -> None:
        state = self._state.get(upstream)
        if state is not None:
            state.busy.discard(slot)

    def forget(self, upstream: str) -> None:
        self._state.pop(upstream, None)

    def owners(self, upstream: str) -> list[str | None]:
        state = self._state.get(upstream)
        return list(state.owner) if state is not None else []
