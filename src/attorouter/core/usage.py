"""Watching a response go by: token usage, text deltas and SSE framing.

Nothing here keeps text. The observer holds at most one partially received SSE event (and,
for non-streaming responses, a size-capped copy used only to read the ``usage`` block).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .monitor import summarize_embedding_reply

MAX_JSON_BODY = 2 * 1024 * 1024
TAIL_BYTES = 8 * 1024
MAX_PARTIAL_EVENT = 16 * 1024 * 1024


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0


def parse_usage(value: Any) -> Usage | None:
    """Read an OpenAI-style ``usage`` object; None if it isn't one."""
    if not isinstance(value, dict):
        return None
    prompt = value.get("prompt_tokens", value.get("input_tokens"))  # image models say input_*
    completion = value.get("completion_tokens", value.get("output_tokens"))
    if not isinstance(prompt, int) and not isinstance(completion, int):
        total = value.get("total_tokens")  # rerank servers report only a total
        return Usage(total) if isinstance(total, int) else None
    details = value.get("prompt_tokens_details") or value.get("input_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    return Usage(
        prompt if isinstance(prompt, int) else 0,
        completion if isinstance(completion, int) else 0,
        cached if isinstance(cached, int) else 0,
    )


def parse_anthropic_usage(value: Any) -> Usage | None:
    """Read an Anthropic ``usage`` object (cache tokens count towards the prompt)."""
    if not isinstance(value, dict):
        return None
    base = value.get("input_tokens")
    output = value.get("output_tokens")
    if not isinstance(base, int) and not isinstance(output, int):
        return None
    read = value.get("cache_read_input_tokens")
    created = value.get("cache_creation_input_tokens")
    read = read if isinstance(read, int) else 0
    created = created if isinstance(created, int) else 0
    return Usage(
        (base if isinstance(base, int) else 0) + read + created,
        output if isinstance(output, int) else 0,
        read,
    )


def parse_ollama_usage(value: Any) -> Usage | None:
    """Read Ollama's counters from a final chat/generate/embed object."""
    if not isinstance(value, dict):
        return None
    prompt = value.get("prompt_eval_count")
    completion = value.get("eval_count")
    if not isinstance(prompt, int) and not isinstance(completion, int):
        return None
    return Usage(
        prompt if isinstance(prompt, int) else 0, completion if isinstance(completion, int) else 0
    )


def split_lines(buffer: bytearray) -> list[bytes]:
    """Remove and return every complete line (NDJSON framing) with its newline."""
    lines: list[bytes] = []
    while (index := buffer.find(b"\n")) != -1:
        lines.append(bytes(buffer[: index + 1]))
        del buffer[: index + 1]
    return lines


def split_events(buffer: bytearray) -> list[bytes]:
    """Remove and return every complete SSE event (with its trailing blank line)."""
    events: list[bytes] = []
    while True:
        positions = [
            (i, len(sep)) for sep in (b"\n\n", b"\r\n\r\n") if (i := buffer.find(sep)) != -1
        ]
        if not positions:
            return events
        index, size = min(positions)
        end = index + size
        events.append(bytes(buffer[:end]))
        del buffer[:end]


def event_data(event: bytes) -> bytes | None:
    """The joined ``data:`` payload of one SSE event, or None if it has none."""
    parts = []
    for line in event.splitlines():
        if line.startswith(b"data:"):
            parts.append(line[5:].removeprefix(b" "))
    return b"\n".join(parts) if parts else None


class ResponseObserver:
    """Feeds on response chunks; returns the bytes to forward to the client.

    Without ``strip_usage`` the chunks are forwarded untouched, instantly. With it, whole SSE
    events are forwarded (the usage-only event we asked the upstream for is dropped).
    """

    def __init__(
        self,
        *,
        sse: bool,
        strip_usage: bool = False,
        want_text: bool = False,
        on_text: Callable[[str | None, Any, str | None], None] | None = None,
        on_finish_reason: Callable[[str], None] | None = None,
        dialect: str = "openai",
        ndjson: bool = False,
        opaque: bool = False,
        on_response_id: Callable[[str], None] | None = None,
    ) -> None:
        self._on_response_id = on_response_id
        self._response_id_seen = False
        self.dialect = dialect
        self.ndjson = ndjson
        self.opaque = opaque  # not JSON at all (audio): count bytes, parse nothing
        sse = sse or ndjson
        self.sse = sse
        self._strip = strip_usage and sse
        self._want_text = want_text and on_text is not None
        self._on_text = on_text
        self._on_finish_reason = on_finish_reason
        self.usage: Usage | None = None
        self.events = 0  # data events seen: a rough token count when no usage is reported
        self.finish_reason: str | None = None
        self.json_body: dict[str, Any] | None = None
        self.body_bytes = 0
        self.json_text_chars = 0  # reply length of a non-streaming response, for estimates
        #: when a stream first carried generated content (text, reasoning or a tool call): the
        #: time to first token. Role-only and metadata events don't count. Streams only.
        self.first_content_at: float | None = None
        self._partial = bytearray()
        self._json = bytearray()
        self._tail = bytearray()
        self._overflow = False

    # ---------------------------------------------------------------- feeding

    def feed(self, chunk: bytes) -> bytes:
        self.body_bytes += len(chunk)
        if self.opaque:
            return chunk
        if not self.sse:
            self._feed_json(chunk)
            return chunk
        self._partial += chunk
        events = split_lines(self._partial) if self.ndjson else split_events(self._partial)
        if len(self._partial) > MAX_PARTIAL_EVENT:
            self._partial.clear()  # a hostile or broken stream; stop tracking, keep forwarding
        forward = []
        for event in events:
            if self._inspect(event):
                forward.append(event)
        return b"".join(forward) if self._strip else chunk

    def finish(self) -> bytes:
        """Called at end of stream; returns any held-back bytes (strip mode only)."""
        leftover = bytes(self._partial)
        self._partial.clear()
        if self.sse and leftover and self._inspect(leftover) and self._strip:
            return leftover
        if not self.sse and not self.opaque:
            self._finish_json()
        return b""

    def _feed_json(self, chunk: bytes) -> None:
        self._tail += chunk
        if len(self._tail) > TAIL_BYTES:
            del self._tail[:-TAIL_BYTES]
        if not self._overflow:
            self._json += chunk
            if len(self._json) > MAX_JSON_BODY:
                self._overflow = True
                self._json.clear()

    def _finish_json(self) -> None:
        if not self._overflow:
            try:
                parsed = json.loads(self._json)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                self.json_body = parsed
                if self.dialect == "ollama":
                    self.usage = parse_ollama_usage(parsed)
                else:
                    self.usage = self._parse_usage(parsed.get("usage"))
        else:
            index = self._tail.rfind(b'"usage"')
            if index != -1:
                try:
                    colon = self._tail.index(b":", index)
                    value, _ = json.JSONDecoder().raw_decode(
                        self._tail[colon + 1 :].decode("utf-8", "ignore").lstrip()
                    )
                    self.usage = self._parse_usage(value)
                except (ValueError, UnicodeDecodeError):
                    pass
        self._json.clear()
        self._tail.clear()
        self._emit_json_text()

    # ------------------------------------------------------------ inspection

    def _parse_usage(self, value: Any) -> Usage | None:
        if self.dialect == "anthropic":
            return parse_anthropic_usage(value)
        return parse_usage(value)

    def _inspect_anthropic(self, payload: dict[str, Any]) -> None:
        kind = payload.get("type")
        if kind == "message_start":
            usage = parse_anthropic_usage((payload.get("message") or {}).get("usage"))
            if usage is not None:
                self.usage = usage
        elif kind == "message_delta":
            reported = payload.get("usage")
            usage = parse_anthropic_usage(reported)
            if usage is not None:
                previous = self.usage or Usage()
                has_input = isinstance(reported, dict) and any(
                    k in reported for k in ("input_tokens", "cache_read_input_tokens")
                )
                self.usage = Usage(
                    usage.prompt_tokens if has_input else previous.prompt_tokens,
                    usage.completion_tokens or previous.completion_tokens,
                    usage.cached_tokens if has_input else previous.cached_tokens,
                )
            reason = (payload.get("delta") or {}).get("stop_reason")
            if isinstance(reason, str):
                self.finish_reason = reason
                if self._on_finish_reason:
                    self._on_finish_reason(reason)
        elif self._want_text and kind == "content_block_start":
            block = payload.get("content_block") or {}
            if block.get("type") == "tool_use":
                call = {
                    "index": payload.get("index", 0),
                    "id": block.get("id"),
                    "function": {"name": block.get("name"), "arguments": ""},
                }
                self._emit({"tool_calls": [call]})
        elif self._want_text and kind == "content_block_delta":
            delta = payload.get("delta") or {}
            if delta.get("type") == "text_delta":
                self._emit({"content": delta.get("text")})
            elif delta.get("type") == "thinking_delta":
                self._emit({"reasoning_content": delta.get("thinking")})
            elif delta.get("type") == "input_json_delta":
                call = {
                    "index": payload.get("index", 0),
                    "function": {"arguments": delta.get("partial_json")},
                }
                self._emit({"tool_calls": [call]})

    def _see_response(self, response: dict[str, Any], *, final: bool) -> None:
        """A Responses API object (the whole reply, or the ``response`` of a stream event)."""
        response_id = response.get("id")
        if isinstance(response_id, str) and not self._response_id_seen:
            self._response_id_seen = True
            if self._on_response_id is not None:
                self._on_response_id(response_id)
        usage = parse_usage(response.get("usage"))
        if usage is not None:
            self.usage = usage
        status = response.get("status")
        if final and isinstance(status, str):
            details = response.get("incomplete_details")
            reason = details.get("reason") if isinstance(details, dict) else None
            self.finish_reason = reason if isinstance(reason, str) else status
            if self._on_finish_reason:
                self._on_finish_reason(self.finish_reason)

    def _inspect_responses(self, payload: dict[str, Any]) -> None:
        kind = payload.get("type")
        response = payload.get("response")
        if isinstance(response, dict):
            final = kind in ("response.completed", "response.incomplete", "response.failed")
            self._see_response(response, final=final)
        if not self._want_text:
            return
        if kind == "response.output_text.delta":
            self._emit({"content": payload.get("delta")})
        elif kind in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
            self._emit({"reasoning_content": payload.get("delta")})
        elif kind == "response.output_item.added":
            item = payload.get("item")
            if isinstance(item, dict) and item.get("type") == "function_call":
                call = {
                    "index": payload.get("output_index", 0),
                    "id": item.get("call_id") or item.get("id"),
                    "function": {"name": item.get("name"), "arguments": ""},
                }
                self._emit({"tool_calls": [call]})
        elif kind == "response.function_call_arguments.delta":
            call = {
                "index": payload.get("output_index", 0),
                "function": {"arguments": payload.get("delta")},
            }
            self._emit({"tool_calls": [call]})

    def _emit_responses_json(self, body: dict[str, Any]) -> None:
        self._see_response(body, final=True)
        for item in body.get("output") or []:
            if not isinstance(item, dict) or item.get("type") != "message":
                continue
            for part in item.get("content") or []:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    self.json_text_chars += len(part["text"])
                    if self._want_text:
                        self._emit({"content": part["text"]})

    def _inspect_ollama(self, payload: dict[str, Any]) -> None:
        """One NDJSON object of an Ollama chat/generate stream (or its single JSON reply)."""
        if self._want_text:
            message = payload.get("message")
            if isinstance(message, dict):
                delta = {
                    "content": message.get("content"),
                    "reasoning_content": message.get("thinking"),
                    "tool_calls": message.get("tool_calls"),
                }
            else:
                delta = {
                    "content": payload.get("response"),
                    "reasoning_content": payload.get("thinking"),
                }
            self._emit(delta)
        if payload.get("done") is True:
            usage = parse_ollama_usage(payload)
            if usage is not None:
                self.usage = usage
            reason = payload.get("done_reason")
            if isinstance(reason, str):
                self.finish_reason = reason
                if self._on_finish_reason:
                    self._on_finish_reason(reason)

    def _inspect(self, event: bytes) -> bool:
        """Look at one SSE event. Returns False if it must not reach the client."""
        data = event.strip() or None if self.ndjson else event_data(event)
        if data is None or data.strip() == b"[DONE]":
            return True
        self.events += 1
        anthropic = self.dialect == "anthropic"
        ollama = self.dialect == "ollama"
        responses = self.dialect == "responses"
        needs_parse = (
            self.first_content_at is None  # parse events only until the first token is seen
            or (responses and b'"response"' in data)
            or self._want_text
            or b'"usage"' in data
            or b'"finish_reason"' in data
            or (anthropic and b'"stop_reason"' in data)
            or (ollama and b'"done"' in data)
        )
        if not needs_parse:
            return True
        try:
            payload = json.loads(data)
        except ValueError:
            return True
        if not isinstance(payload, dict):
            return True
        if self.first_content_at is None and self._has_content(payload):
            self.first_content_at = time.monotonic()
        if anthropic:
            self._inspect_anthropic(payload)
            return True
        if ollama:
            self._inspect_ollama(payload)
            return True
        if responses:
            self._inspect_responses(payload)
            return True
        usage = parse_usage(payload.get("usage"))
        if usage is not None:
            self.usage = usage
            if self._strip and not payload.get("choices"):
                self.events -= 1
                return False  # the usage-only chunk the client never asked for
        choices = payload.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            choice = choices[0]
            reason = choice.get("finish_reason")
            if isinstance(reason, str):
                self.finish_reason = reason
                if self._on_finish_reason:
                    self._on_finish_reason(reason)
            delta = choice.get("delta")
            if delta is None and isinstance(choice.get("text"), str):
                delta = {"content": choice["text"]}  # legacy /v1/completions
            if self._want_text and isinstance(delta, dict):
                self._emit(delta)
        return True

    def _has_content(self, payload: dict[str, Any]) -> bool:
        """Does this stream event carry generated output, rather than a role or other metadata?"""
        kind = payload.get("type")
        if self.dialect == "anthropic":
            if kind == "content_block_start":
                return (payload.get("content_block") or {}).get("type") == "tool_use"
            if kind == "content_block_delta":
                delta = payload.get("delta") or {}
                return bool(delta.get("text") or delta.get("thinking") or delta.get("partial_json"))
            return False
        if self.dialect == "responses":
            if kind in (
                "response.output_text.delta",
                "response.reasoning_summary_text.delta",
                "response.reasoning_text.delta",
                "response.function_call_arguments.delta",
            ):
                return bool(payload.get("delta"))
            item = payload.get("item")
            return (
                kind == "response.output_item.added"
                and isinstance(item, dict)
                and item.get("type") == "function_call"
            )
        if self.dialect == "ollama":
            message = payload.get("message")
            if isinstance(message, dict):
                return bool(
                    message.get("content") or message.get("thinking") or message.get("tool_calls")
                )
            return bool(payload.get("response") or payload.get("thinking"))
        choices = payload.get("choices")
        if not (isinstance(choices, list) and choices and isinstance(choices[0], dict)):
            return False
        delta = choices[0].get("delta")
        if delta is None:
            delta = {"content": choices[0].get("text")}  # legacy /v1/completions
        return isinstance(delta, dict) and bool(
            delta.get("content")
            or delta.get("reasoning_content")
            or delta.get("reasoning")
            or delta.get("tool_calls")
        )

    def _emit(self, delta: dict[str, Any]) -> None:
        assert self._on_text is not None
        text = delta.get("content") if isinstance(delta.get("content"), str) else None
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        calls = delta.get("tool_calls")
        if text or calls or reasoning:
            self._on_text(
                text or None, calls or None, reasoning if isinstance(reasoning, str) else None
            )

    def _emit_json_text(self) -> None:
        body = self.json_body
        if body is None:
            return
        summary = summarize_embedding_reply(body)
        if summary is not None:
            if self._want_text:
                self._emit({"content": json.dumps(summary, ensure_ascii=False)})
            return
        if self.dialect == "anthropic":
            self._emit_anthropic_json(body)
            return
        if self.dialect == "responses":
            self._emit_responses_json(body)
            return
        if self.dialect == "ollama":
            message = body.get("message")
            text = message.get("content") if isinstance(message, dict) else body.get("response")
            if isinstance(text, str):
                self.json_text_chars = len(text)
            self._inspect_ollama(body)
            return
        choices = body.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message")
            if message is None and isinstance(choices[0].get("text"), str):
                message = {"content": choices[0]["text"]}  # legacy /v1/completions
            if isinstance(message, dict):
                if isinstance(message.get("content"), str):
                    self.json_text_chars = len(message["content"])
                if self._want_text:
                    self._emit(message)
            reason = choices[0].get("finish_reason")
            if isinstance(reason, str):
                self.finish_reason = reason
                if self._on_finish_reason:
                    self._on_finish_reason(reason)

    def _emit_anthropic_json(self, body: dict[str, Any]) -> None:
        calls = []
        for block in body.get("content") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                self.json_text_chars += len(block["text"])
                if self._want_text:
                    self._emit({"content": block["text"]})
            elif block.get("type") == "thinking" and self._want_text:
                self._emit({"reasoning_content": block.get("thinking")})
            elif block.get("type") == "tool_use":
                calls.append(
                    {
                        "id": block.get("id"),
                        "function": {
                            "name": block.get("name"),
                            "arguments": json.dumps(block.get("input", {})),
                        },
                    }
                )
        if calls and self._want_text:
            self._emit({"tool_calls": calls})
        reason = body.get("stop_reason")
        if isinstance(reason, str):
            self.finish_reason = reason
            if self._on_finish_reason:
                self._on_finish_reason(reason)
