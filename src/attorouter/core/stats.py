"""Usage statistics: counters in time buckets, kept in memory and flushed to ``stats.json``.

Counters are kept at several resolutions at once (tiers, e.g. hourly for a week, daily for a
year). Every finished request is added to the current bucket of every tier, so a coarse tier is
just another independent set of counters and needs no rollup job.

Only numbers are stored, never prompt or response text.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

log = logging.getLogger("attorouter.stats")

VERSION = 2
WEEK = 7 * 86400
WEEK_ORIGIN = 4 * 86400  # epoch day 0 is a Thursday; buckets of whole weeks start on Mondays
DIMENSIONS = ("key", "group", "router", "upstream")
COUNTERS = (
    "requests",
    "failed",
    "cancelled",
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "estimated",
)
METRICS = (*COUNTERS, "total_tokens")

Counters = dict[str, int]
Bucket = dict[str, dict[str, Counters]]


def _empty_bucket() -> Bucket:
    return {dim: {} for dim in DIMENSIONS}


def _add(target: Counters, source: Counters) -> None:
    for name, value in source.items():
        if value:
            target[name] = target.get(name, 0) + value


def metric_value(counters: Counters, metric: str) -> int:
    if metric == "total_tokens":
        return counters.get("prompt_tokens", 0) + counters.get("completion_tokens", 0)
    return counters.get(metric, 0)


class _Tier:
    """Counters at one resolution."""

    def __init__(self, bucket: float, retention: float) -> None:
        self.bucket_seconds = max(1, int(bucket))
        self.retention = retention
        self.origin = WEEK_ORIGIN if self.bucket_seconds % WEEK == 0 else 0
        self.buckets: dict[int, Bucket] = {}

    def start_of(self, when: float) -> int:
        size = self.bucket_seconds
        return int((when - self.origin) // size) * size + self.origin

    def bucket_for(self, when: float) -> Bucket:
        return self.buckets.setdefault(self.start_of(when), _empty_bucket())

    def prune(self, now: float) -> None:
        oldest = now - self.retention
        for start in [s for s in self.buckets if s + self.bucket_seconds <= oldest]:
            del self.buckets[start]

    def regroup(self, buckets: dict[int, Bucket]) -> dict[int, Bucket]:
        merged: dict[int, Bucket] = {}
        for start, bucket in buckets.items():
            target = merged.setdefault(self.start_of(start), _empty_bucket())
            for dim in DIMENSIONS:
                for name, counters in bucket[dim].items():
                    _add(target[dim].setdefault(name, {}), counters)
        return merged


class StatsStore:
    def __init__(
        self,
        *,
        tiers: Sequence[tuple[float, float]],
        path: Path | None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """``tiers`` is ``(bucket seconds, retention seconds)``, finest first."""
        if not tiers:
            raise ValueError("at least one stats tier is required")
        self._tiers = [_Tier(bucket, retention) for bucket, retention in tiers]
        self.path = path
        self._clock = clock
        self.persistent = path is not None
        self.dirty = False
        if path is not None:
            self._load(path)

    @property
    def bucket_sizes(self) -> list[int]:
        return [tier.bucket_seconds for tier in self._tiers]

    # ---------------------------------------------------------------- recording

    def record(
        self, dimension: str, name: str, counters: Counters, when: float | None = None
    ) -> None:
        when = self._clock() if when is None else when
        for tier in self._tiers:
            _add(tier.bucket_for(when)[dimension].setdefault(name, {}), counters)
        self.dirty = True

    def record_request(
        self, *, key: str, group: str, router: str, counters: Counters, when: float | None = None
    ) -> None:
        """Count one finished request once for its key, group and router."""
        self.record("key", key, counters, when)
        self.record("group", group, counters, when)
        self.record("router", router, counters, when)

    # ------------------------------------------------------------------ queries

    def _prune(self) -> None:
        now = self._clock()
        for tier in self._tiers:
            tier.prune(now)

    def raw(self) -> dict[str, Any]:
        self._prune()
        return {
            "version": VERSION,
            "updated": int(self._clock()),
            "tiers": [
                {
                    "bucket_seconds": tier.bucket_seconds,
                    "retention": int(tier.retention),
                    "buckets": [{"t": t, **tier.buckets[t]} for t in sorted(tier.buckets)],
                }
                for tier in self._tiers
            ],
        }

    def _pick(self, start: float | None, now: float, bucket: int | None) -> _Tier:
        """The tier to answer a query from: the finest one that reaches back to ``start``."""
        if bucket is not None:
            for tier in self._tiers:
                if tier.bucket_seconds == bucket:
                    return tier
            sizes = ", ".join(str(t.bucket_seconds) for t in self._tiers)
            raise ValueError(f"bucket must be one of {sizes} (seconds)")
        if start is None:
            return self._tiers[-1]  # everything retained
        for tier in self._tiers:
            if start >= now - tier.retention:
                return tier
        return self._tiers[-1]

    def series(
        self,
        by: str,
        metric: str,
        start: float | None = None,
        end: float | None = None,
        bucket: int | None = None,
    ) -> dict[str, Any]:
        """One series per name over the buckets in [start, end], including empty buckets.

        Answered from the finest tier that still holds ``start`` (the coarsest when ``start`` is
        omitted), or from the tier with ``bucket`` seconds when that is given.
        """
        if by not in DIMENSIONS:
            raise ValueError(f"by must be one of {', '.join(DIMENSIONS)}")
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {', '.join(METRICS)}")
        self._prune()
        now = self._clock()
        tier = self._pick(start, now, bucket)
        end = now if end is None else end
        oldest = now - tier.retention  # nothing older than this is kept
        start = oldest if start is None else max(start, oldest)
        size = tier.bucket_seconds
        times = list(range(tier.start_of(start), int(end) + 1, size))
        index = {t: i for i, t in enumerate(times)}
        series: dict[str, list[int]] = {}
        for t, data in tier.buckets.items():
            i = index.get(t)
            if i is None:
                continue
            for name, counters in data[by].items():
                values = series.setdefault(name, [0] * len(times))
                values[i] += metric_value(counters, metric)
        totals = {name: sum(values) for name, values in series.items()}
        return {
            "by": by,
            "metric": metric,
            "bucket_seconds": size,
            "tiers": [
                {"bucket_seconds": t.bucket_seconds, "retention": int(t.retention)}
                for t in self._tiers
            ],
            "times": times,
            "series": series,
            "totals": totals,
            "persistent": self.persistent,
        }

    # -------------------------------------------------------------- persistence

    def _load(self, path: Path) -> None:
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text())
            version = data.get("version")
            if version == 1:  # one resolution at the top level
                sections = [{"bucket_seconds": data["bucket_seconds"], "buckets": data["buckets"]}]
            elif version == VERSION:
                sections = data["tiers"]
            else:
                raise ValueError("unknown version")
            saved: dict[int, dict[int, Bucket]] = {}
            for section in sections:
                size = int(section["bucket_seconds"])
                if size in saved:
                    raise ValueError("duplicate tier")
                saved[size] = {
                    int(b["t"]): {d: b.get(d, {}) for d in DIMENSIONS} for b in section["buckets"]
                }
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            self._move_aside(path, f"cannot be read ({type(exc).__name__})")
            return
        for tier in self._tiers:
            size = tier.bucket_seconds
            if size in saved:
                tier.buckets = saved[size]
                continue
            finer = [s for s in saved if size % s == 0]
            if finer:  # a resolution we now keep but did not before: seed it from a finer one
                source = max(finer)
                tier.buckets = tier.regroup(saved[source])
                log.info("stats: built %ds buckets from the saved %ds buckets", size, source)
        kept = set(self.bucket_sizes)
        dropped = [size for size, buckets in saved.items() if size not in kept and buckets]
        if dropped:
            self._archive(
                path,
                f"held {', '.join(f'{s}s' for s in dropped)} buckets that are no longer configured",
            )
        self._prune()

    def _archive(self, path: Path, why: str) -> None:
        new = path.with_name(f"{path.stem}.{int(self._clock())}{path.suffix}")
        try:
            shutil.copy2(path, new)
            log.warning("stats file %s %s; a copy was kept as %s", path, why, new.name)
        except OSError:
            log.warning("stats file %s %s and could not be copied aside", path, why)

    def _move_aside(self, path: Path, why: str) -> None:
        new = path.with_name(f"{path.name}.corrupt-{int(self._clock())}")
        try:
            os.replace(path, new)
            log.warning("stats file %s %s; moved to %s and starting fresh", path, why, new.name)
        except OSError:
            log.warning("stats file %s %s and could not be moved aside; starting fresh", path, why)

    def serialize(self) -> str:
        """The file contents. Call on the event loop; hand the string to ``write`` anywhere."""
        return json.dumps(self.raw(), separators=(",", ":"))

    def write(self, payload: str) -> bool:
        """Write the stats file atomically. Returns False if there is nowhere to write."""
        if self.path is None:
            return False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=f".{self.path.name}.", dir=self.path.parent)
            with os.fdopen(fd, "w") as handle:
                handle.write(payload)
            os.replace(tmp, self.path)
        except OSError as exc:
            log.warning("could not write stats to %s: %s", self.path, exc.strerror)
            self.persistent = False
            return False
        self.persistent = True
        return True

    def flush(self) -> bool:
        ok = self.write(self.serialize())
        if ok:
            self.dirty = False
        return ok
