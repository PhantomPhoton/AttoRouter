"""The live request monitor: request traces, an event stream, and per-key body capture.

Prompt and response text only ever flows through :class:`BodyTap`, straight to the admin
WebSocket subscribers that asked for it. Nothing here stores it.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

RECENT_REQUESTS = 200
QUEUE_SIZE = 1000

_DATA_URL = re.compile(r"^data:([^;,]+)[;,]")


def redact_images(value: Any) -> Any:
    """A copy of a request body with inline (base64) images replaced by a placeholder."""
    if isinstance(value, dict):
        if value.get("type") == "base64" and isinstance(value.get("data"), str):
            # an Anthropic image/document source
            kind = value.get("media_type") or "unknown"
            return {**value, "data": f"[inline {kind}, {len(value['data']) * 3 // 4 // 1024} KB]"}
        out = {}
        for key, item in value.items():
            if key == "url" and isinstance(item, str) and item.startswith("data:"):
                match = _DATA_URL.match(item)
                kind = match.group(1) if match else "unknown"
                out[key] = f"[image: {kind}, {len(item) * 3 // 4 // 1024} KB]"
            else:
                out[key] = redact_images(item)
        return out
    if isinstance(value, list):
        return [redact_images(item) for item in value]
    return value


def _vector_placeholder(value: Any) -> str | None:
    """``[vector: N dims]`` when ``value`` is a numeric list; otherwise None."""
    if isinstance(value, list) and (not value or isinstance(value[0], (int, float))):
        return f"[vector: {len(value)} dims]"
    return None


def summarize_embedding_reply(body: dict[str, Any]) -> dict[str, Any] | None:
    """A copy of an embedding reply with vectors replaced by size placeholders.

    Returns None when ``body`` is not an OpenAI or Ollama embedding response, so callers can
    fall through to normal text capture.
    """
    data = body.get("data")
    if isinstance(data, list) and any(
        isinstance(item, dict) and "embedding" in item for item in data
    ):
        return _redact_embedding_vectors(body)
    if "embeddings" in body and isinstance(body.get("embeddings"), list):
        return _redact_embedding_vectors(body)
    if "embedding" in body and isinstance(body.get("embedding"), list):
        return _redact_embedding_vectors(body)
    return None


def _redact_embedding_vectors(value: Any) -> Any:
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key == "embedding":
                out[key] = _vector_placeholder(item) or _redact_embedding_vectors(item)
            elif key == "embeddings" and isinstance(item, list):
                out[key] = [_vector_placeholder(v) or _redact_embedding_vectors(v) for v in item]
            else:
                out[key] = _redact_embedding_vectors(item)
        return out
    if isinstance(value, list):
        return [_redact_embedding_vectors(item) for item in value]
    return value


#: client endpoint -> (what the monitor calls it, whose API it belongs to)
ENDPOINTS: dict[str, tuple[str, str]] = {
    "/chat/completions": ("chat", "openai"),
    "/completions": ("completions", "openai"),
    "/messages": ("messages", "anthropic"),
    "/responses": ("responses", "openai"),
    "/embeddings": ("embeddings", "openai"),
    "/rerank": ("rerank", "openai"),
    "/audio/transcriptions": ("transcription", "openai"),
    "/audio/speech": ("speech", "openai"),
    "/images/generations": ("images", "openai"),
    "/api/chat": ("chat", "ollama"),
    "/api/generate": ("generate", "ollama"),
    "/api/embed": ("embed", "ollama"),
    "/api/embeddings": ("embed", "ollama"),
}


def describe_endpoint(suffix: str) -> tuple[str, str]:
    return ENDPOINTS.get(suffix, (suffix.strip("/"), ""))


@dataclass
class Trace:
    """What the monitor knows about one request."""

    id: str
    key: str
    model: str
    router: str
    priority: int
    endpoint: str = ""  # how the client called us: "chat", "messages", "ollama chat", ...
    api: str = ""  # whose API that is: openai, anthropic or ollama
    needs: list[str] = field(default_factory=list)  # capabilities the request needs (tools, ...)
    placement: list[dict[str, Any]] = field(default_factory=list)
    stream: bool = False
    has_body: bool = False
    state: str = "received"  # received, queued, routed, streaming, completed, failed, cancelled
    status: str = "received"  # the line of text the monitor shows for it
    upstream: str | None = None
    upstream_model: str | None = None
    upstream_type: str | None = None  # openai, anthropic or ollama: the protocol it spoke
    queue_pos: int | None = None
    affinity: bool = False
    cached_tokens: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    estimated: bool = False
    finish_reason: str | None = None
    error: str | None = None
    attempts: int = 0
    ts: float = field(default_factory=time.time)
    started: float = field(default_factory=time.monotonic)
    queued_ms: float | None = None
    queued_since: float | None = None  # wall clock when it entered the queue (for a live wait)
    ttft_ms: float | None = None
    sent_since: float | None = None  # wall clock when the request went upstream (live TTFT)
    generating_since: float | None = None  # wall clock of first token; live tok/s until done
    duration_ms: float | None = None
    done: bool = False

    def to_dict(self) -> dict[str, Any]:
        tokens_per_s = None
        if self.completion_tokens and self.duration_ms and self.ttft_ms is not None:
            generating = self.duration_ms - self.ttft_ms
            if generating > 0:
                tokens_per_s = round(self.completion_tokens / (generating / 1000), 1)
        elif (
            not self.done
            and self.generating_since is not None
            and self.completion_tokens
            and self.completion_tokens > 0
        ):
            generating = time.time() - self.generating_since
            if generating > 0:
                tokens_per_s = round(self.completion_tokens / generating, 1)
        return {
            "id": self.id,
            "ts": self.ts,
            "state": self.state,
            "status": self.status,
            "key": self.key,
            "model": self.model,
            "router": self.router,
            "upstream": self.upstream,
            "upstream_model": self.upstream_model,
            "upstream_type": self.upstream_type,
            "endpoint": self.endpoint,
            "api": self.api,
            "needs": self.needs,
            "placement": self.placement,
            "stream": self.stream,
            "priority": self.priority,
            "queue_pos": self.queue_pos,
            "affinity": self.affinity,
            "cached_tokens": self.cached_tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "estimated": self.estimated,
            "finish_reason": self.finish_reason,
            "error": self.error,
            "attempts": self.attempts,
            "queued_ms": self.queued_ms,
            "queued_since": self.queued_since,
            "ttft_ms": self.ttft_ms,
            "sent_since": self.sent_since,
            "generating_since": self.generating_since,
            "duration_ms": self.duration_ms,
            "tokens_per_s": tokens_per_s,
            "has_body": self.has_body,
        }


class Subscriber:
    """One admin WebSocket connection. Its queue is bounded so a slow browser can never
    slow a request down or grow server memory: overflow is dropped and reported."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(QUEUE_SIZE)
        self.resync = False  # metadata overflowed: send a fresh snapshot
        self.missed = 0  # text events dropped

    def push(self, event: dict[str, Any]) -> None:
        try:
            self.queue.put_nowait(event)
        except asyncio.QueueFull:
            if event["type"].startswith("request.") and event["type"] != "request.update":
                self.missed += 1
            else:
                self.resync = True


class BodyTap:
    """Sends one request's text to every connected watcher. Only exists while one is connected."""

    def __init__(self, monitor: Monitor, request_id: str) -> None:
        self._monitor = monitor
        self._id = request_id

    def request(self, body: dict[str, Any]) -> None:
        self._send(
            {
                "type": "request.body",
                "id": self._id,
                "request": redact_images(body),
                "as_sent": None,
            }
        )

    def delta(self, text: str | None, tool_calls: Any = None, reasoning: str | None = None) -> None:
        event: dict[str, Any] = {
            "type": "request.delta",
            "id": self._id,
            "text": text,
            "tool_calls": tool_calls,
        }
        if reasoning:
            event["reasoning"] = reasoning
        self._send(event)

    def end(self, finish_reason: str | None, error: str | None) -> None:
        self._send(
            {"type": "request.end", "id": self._id, "finish_reason": finish_reason, "error": error}
        )

    def _send(self, event: dict[str, Any]) -> None:
        for sub in self._monitor.subscribers:
            sub.push(event)


class Monitor:
    def __init__(self, snapshot_upstreams: Callable[[], list[dict[str, Any]]]) -> None:
        self._snapshot_upstreams = snapshot_upstreams
        self.active: dict[str, Trace] = {}
        self.recent: deque[Trace] = deque(maxlen=RECENT_REQUESTS)
        self.subscribers: set[Subscriber] = set()

    # ----------------------------------------------------------- subscriptions

    def subscribe(self) -> Subscriber:
        sub = Subscriber()
        self.subscribers.add(sub)
        return sub

    def unsubscribe(self, sub: Subscriber) -> None:
        self.subscribers.discard(sub)

    def publish(self, event: dict[str, Any]) -> None:
        for sub in self.subscribers:
            sub.push(event)

    def snapshot(self) -> dict[str, Any]:
        return {
            "type": "snapshot",
            "upstreams": self._snapshot_upstreams(),
            "requests": [t.to_dict() for t in (*self.recent, *self.active.values())],
        }

    # ------------------------------------------------------------------ traces

    def begin(self, trace: Trace) -> Trace:
        self.active[trace.id] = trace
        self._publish(trace)
        return trace

    def update(
        self, trace: Trace, state: str | None = None, status: str | None = None, **fields: Any
    ) -> None:
        if trace.done:
            return
        if state is not None:
            trace.state = state
        if status is not None:
            trace.status = status
        for name, value in fields.items():
            setattr(trace, name, value)
        self._publish(trace)

    def finish(self, trace: Trace, state: str, status: str, **fields: Any) -> None:
        if trace.done:
            return
        trace.duration_ms = round((time.monotonic() - trace.started) * 1000, 1)
        trace.queue_pos = None
        self.update(trace, state, status, **fields)
        trace.done = True
        self.active.pop(trace.id, None)
        self.recent.append(trace)

    def tap_for(self, trace: Trace, capture: bool) -> BodyTap | None:
        """A tap if this request's key captures bodies and someone is watching right now."""
        if capture and self.subscribers:
            trace.has_body = True
            return BodyTap(self, trace.id)
        return None

    def _publish(self, trace: Trace) -> None:
        if self.subscribers:
            self.publish({"type": "request.update", **trace.to_dict()})
