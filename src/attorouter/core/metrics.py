"""Prometheus metrics: monotonic counters and histograms kept in memory, gauges read live.

Always recorded (it is a few dict updates per request); only served when
``admin.metrics`` is on. Label values are config names (keys, models, upstreams), so
cardinality is bounded by the config. Nothing here ever sees prompt or response text.
"""

from __future__ import annotations

import bisect
from collections.abc import Iterable

Labels = tuple[tuple[str, str], ...]
Gauge = tuple[str, str, list[tuple[dict[str, str], float]]]  # (name, help, samples)

LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600)
WAIT_BUCKETS = (0.005, 0.025, 0.1, 0.5, 1, 2.5, 5, 10, 30, 60)

HELP = {
    "attorouter_requests_total": "Requests by outcome (ok, failed, cancelled, rejected).",
    "attorouter_rate_limited_total": "Requests refused by a per-key rate limit.",
    "attorouter_upstream_failures_total": (
        "Failed attempts against an upstream, including ones that were retried elsewhere, "
        "by reason (timeout, unreachable, removed, http_4xx, http_5xx, http_429, "
        "stream_stalled, stream_failed)."
    ),
    "attorouter_upstream_probes_total": "Active health probes by result (ok, failed).",
    "attorouter_tokens_total": (
        "Tokens by key, model, router, upstream and type (prompt, completion, cached)."
    ),
    "attorouter_estimated_requests_total": (
        "Requests whose token counts were estimated because the upstream reported no usage."
    ),
    "attorouter_request_duration_seconds": "Time from arrival to the end of the response.",
    "attorouter_time_to_first_token_seconds": "Time from routing to the first response byte.",
    "attorouter_queue_wait_seconds": "Time spent waiting for an upstream slot.",
}
BUCKETS = {
    "attorouter_request_duration_seconds": LATENCY_BUCKETS,
    "attorouter_time_to_first_token_seconds": LATENCY_BUCKETS,
    "attorouter_queue_wait_seconds": WAIT_BUCKETS,
}


def _labels(labels: dict[str, str]) -> Labels:
    return tuple(sorted(labels.items()))


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _fmt(labels: Iterable[tuple[str, str]]) -> str:
    inner = ",".join(f'{k}="{_escape(v)}"' for k, v in labels)
    return f"{{{inner}}}" if inner else ""


def _num(value: float) -> str:
    return repr(int(value)) if float(value).is_integer() else repr(float(value))


class Metrics:
    def __init__(self) -> None:
        self._counters: dict[str, dict[Labels, float]] = {}
        # name -> labels -> ([per-bucket counts..., +Inf count], sum)
        self._histograms: dict[str, dict[Labels, tuple[list[int], float]]] = {}

    def inc(self, name: str, labels: dict[str, str], value: float = 1) -> None:
        series = self._counters.setdefault(name, {})
        key = _labels(labels)
        series[key] = series.get(key, 0) + value

    def zero(self, name: str, labels: dict[str, str]) -> None:
        """Make a counter series exist at 0, so it is reported before anything has happened (a
        series that appears only on its first event shows up in graphs as missing, and breaks
        ``rate()`` and ``increase()`` over the first occurrence)."""
        self._counters.setdefault(name, {}).setdefault(_labels(labels), 0)

    def zero_histogram(self, name: str, labels: dict[str, str]) -> None:
        series = self._histograms.setdefault(name, {})
        series.setdefault(_labels(labels), ([0] * (len(BUCKETS[name]) + 1), 0.0))

    def observe(self, name: str, labels: dict[str, str], value: float) -> None:
        bounds = BUCKETS[name]
        series = self._histograms.setdefault(name, {})
        counts, total = series.get(_labels(labels), ([0] * (len(bounds) + 1), 0.0))
        counts[bisect.bisect_left(bounds, value)] += 1
        series[_labels(labels)] = (counts, total + value)

    def render(self, gauges: Iterable[Gauge] = ()) -> str:
        lines: list[str] = []
        for name, help_text, samples in gauges:
            lines += [f"# HELP {name} {help_text}", f"# TYPE {name} gauge"]
            lines += [f"{name}{_fmt(sorted(lab.items()))} {_num(v)}" for lab, v in samples]
        for name in sorted(self._counters):
            lines += [f"# HELP {name} {HELP.get(name, name)}", f"# TYPE {name} counter"]
            for labels, value in sorted(self._counters[name].items()):
                lines.append(f"{name}{_fmt(labels)} {_num(value)}")
        for name in sorted(self._histograms):
            lines += [f"# HELP {name} {HELP.get(name, name)}", f"# TYPE {name} histogram"]
            bounds = BUCKETS[name]
            for labels, (counts, total) in sorted(self._histograms[name].items()):
                running = 0
                for bound, count in zip((*bounds, float("inf")), counts, strict=True):
                    running += count
                    le = "+Inf" if bound == float("inf") else _num(bound)
                    lines.append(f"{name}_bucket{_fmt((*labels, ('le', le)))} {running}")
                lines.append(f"{name}_sum{_fmt(labels)} {_num(round(total, 6))}")
                lines.append(f"{name}_count{_fmt(labels)} {running}")
        return "\n".join(lines) + "\n"
