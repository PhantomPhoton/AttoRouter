"""Where each stored OpenAI Responses object lives.

``/v1/responses`` is stateful: ``previous_response_id`` only means something to the server that
created the response. So, unlike session affinity's soft preference, this is a *hard* pin: a
follow-up goes to that upstream or fails. The table holds only ids, upstream and group names
and the owning key's name (never prompts or replies) and, when ``server.state_dir`` is set, is
saved to a small JSON file so pins survive a restart.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import tempfile
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("attorouter.responses")

VERSION = 1


@dataclass(frozen=True)
class Pin:
    upstream: str
    group: str
    owner: str  # key name: one key must not read or continue another's responses
    created: float


class ResponsePins:
    def __init__(
        self,
        *,
        ttl: float,
        max_entries: int,
        path: Path | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.ttl = ttl
        self.max_entries = max_entries
        self.path = path
        self._clock = clock
        self._pins: OrderedDict[str, Pin] = OrderedDict()
        self.dirty = False
        if path is not None:
            self._load(path)

    def __len__(self) -> int:
        return len(self._pins)

    def put(self, response_id: str, upstream: str, group: str, owner: str) -> None:
        self._pins.pop(response_id, None)
        self._pins[response_id] = Pin(upstream, group, owner, self._clock())
        while len(self._pins) > self.max_entries:
            self._pins.popitem(last=False)
        self.dirty = True

    def get(self, response_id: str) -> Pin | None:
        pin = self._pins.get(response_id)
        if pin is not None and self._clock() - pin.created > self.ttl:
            del self._pins[response_id]
            self.dirty = True
            return None
        return pin

    def delete(self, response_id: str) -> None:
        if self._pins.pop(response_id, None) is not None:
            self.dirty = True

    # ------------------------------------------------------------------ persistence

    def _expire(self) -> None:
        cutoff = self._clock() - self.ttl
        for response_id in [i for i, p in self._pins.items() if p.created < cutoff]:
            del self._pins[response_id]

    def serialize(self) -> str:
        self._expire()
        pins = {i: [p.upstream, p.group, p.owner, int(p.created)] for i, p in self._pins.items()}
        return json.dumps({"version": VERSION, "pins": pins}, separators=(",", ":"))

    def write(self, payload: str) -> bool:
        if self.path is None:
            return False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=f".{self.path.name}.", dir=self.path.parent)
            with os.fdopen(fd, "w") as handle:
                handle.write(payload)
            os.replace(tmp, self.path)
        except OSError as exc:
            log.warning("could not write response pins to %s: %s", self.path, exc.strerror)
            return False
        return True

    def flush(self) -> bool:
        if self.path is None or not self.dirty:
            return False
        ok = self.write(self.serialize())
        if ok:
            self.dirty = False
        return ok

    def _load(self, path: Path) -> None:
        try:
            data = json.loads(path.read_text())
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            log.warning("ignoring unreadable response pins file %s: %s", path, exc)
            return
        if not isinstance(data, dict) or data.get("version") != VERSION:
            return
        loaded = []
        for response_id, entry in (data.get("pins") or {}).items():
            with contextlib.suppress(TypeError, ValueError, IndexError):
                upstream, group, owner, created = entry
                loaded.append((float(created), response_id, Pin(upstream, group, owner, created)))
        for _, response_id, pin in sorted(loaded)[-self.max_entries :]:
            self._pins[response_id] = pin
        self._expire()
