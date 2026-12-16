"""Streaming translators: SSE bytes in one protocol, SSE bytes out in the other.

Each translator is fed raw chunks and returns the bytes to pass on; ``finish()`` flushes
whatever is still owed at the end of the stream. State is a few ids and counters, never text.
For non-streaming (JSON) replies the same classes buffer the single body, in flight only,
and convert it in ``finish()``.
"""

from __future__ import annotations

import json
import time
from typing import Any

from ..core.usage import event_data, split_events
from . import ollama, translate


def sse(payload: dict[str, Any], event: str | None = None) -> bytes:
    head = f"event: {event}\n" if event else ""
    return f"{head}data: {json.dumps(payload, separators=(',', ':'))}\n\n".encode()


class Translator:
    """Base: pass everything through."""

    def feed(self, chunk: bytes) -> bytes:
        return chunk

    def finish(self) -> bytes:
        return b""


class JsonTranslator(Translator):
    """Buffers a whole JSON reply and converts it at the end (in flight only)."""

    def __init__(self, convert: Any) -> None:
        self._convert = convert
        self._buffer = bytearray()

    def feed(self, chunk: bytes) -> bytes:
        self._buffer += chunk
        return b""

    def finish(self) -> bytes:
        raw = bytes(self._buffer)
        self._buffer.clear()
        try:
            parsed = json.loads(raw)
        except ValueError:
            return raw
        return json.dumps(self._convert(parsed)).encode()


class _SseTranslator(Translator):
    def __init__(self) -> None:
        self._partial = bytearray()

    def feed(self, chunk: bytes) -> bytes:
        self._partial += chunk
        out: list[bytes] = []
        for event in split_events(self._partial):
            data = event_data(event)
            if data is None:
                continue
            out.append(self.on_data(data))
        return b"".join(out)

    def finish(self) -> bytes:
        leftover = bytes(self._partial)
        self._partial.clear()
        out = b""
        if leftover.strip() and (data := event_data(leftover)) is not None:
            out = self.on_data(data)
        return out + self.on_end()

    def on_data(self, data: bytes) -> bytes:
        raise NotImplementedError

    def on_end(self) -> bytes:
        return b""


class AnthropicToOpenAI(_SseTranslator):
    """Anthropic message events in, OpenAI ``chat.completion.chunk`` events out."""

    def __init__(self, model: str, *, include_usage: bool) -> None:
        super().__init__()
        self.model = model
        self.include_usage = include_usage
        self.id = "chatcmpl-" + translate.new_id("")
        self.created = int(time.time())
        self.input_usage: dict[str, Any] = {}
        self.output_tokens = 0
        self.finish_reason: str | None = None
        self.tool_index = -1
        self.block_tools: dict[int, int] = {}  # anthropic block index -> openai tool index
        self.sent_role = False
        self.done = False

    def _chunk(self, delta: dict[str, Any], finish: str | None = None) -> bytes:
        return sse(
            {
                "id": self.id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
        )

    def _role(self) -> bytes:
        if self.sent_role:
            return b""
        self.sent_role = True
        return self._chunk({"role": "assistant", "content": ""})

    def on_data(self, data: bytes) -> bytes:
        try:
            event = json.loads(data)
        except ValueError:
            return b""
        if not isinstance(event, dict):
            return b""
        kind = event.get("type")
        if kind == "message_start":
            message = event.get("message") or {}
            self.input_usage = message.get("usage") or {}
            self.output_tokens = self.input_usage.get("output_tokens") or 0
            if message.get("id"):
                self.id = "chatcmpl-" + str(message["id"]).removeprefix("msg_")
            return self._role()
        if kind == "content_block_start":
            block = event.get("content_block") or {}
            if block.get("type") == "tool_use":
                self.tool_index += 1
                self.block_tools[event.get("index", 0)] = self.tool_index
                call = {
                    "index": self.tool_index,
                    "id": block.get("id", ""),
                    "type": "function",
                    "function": {"name": block.get("name", ""), "arguments": ""},
                }
                return self._role() + self._chunk({"tool_calls": [call]})
            return self._role()
        if kind == "content_block_delta":
            delta = event.get("delta") or {}
            dtype = delta.get("type")
            if dtype == "text_delta":
                return self._role() + self._chunk({"content": delta.get("text", "")})
            if dtype == "thinking_delta":
                return self._role() + self._chunk({"reasoning_content": delta.get("thinking", "")})
            if dtype == "input_json_delta":
                index = self.block_tools.get(event.get("index", 0), 0)
                call = {"index": index, "function": {"arguments": delta.get("partial_json", "")}}
                return self._chunk({"tool_calls": [call]})
            return b""
        if kind == "message_delta":
            usage = event.get("usage") or {}
            if usage.get("output_tokens") is not None:
                self.output_tokens = usage["output_tokens"]
            reason = (event.get("delta") or {}).get("stop_reason")
            if reason:
                self.finish_reason = translate.FINISH_TO_OPENAI.get(reason, "stop")
            return b""
        if kind == "message_stop":
            return self._end()
        if kind == "error":
            self.done = True
            error = event.get("error") or {}
            payload = {
                "error": {
                    "message": error.get("message", "upstream error"),
                    "type": error.get("type", "api_error"),
                    "param": None,
                    "code": None,
                }
            }
            return sse(payload)
        return b""  # ping, content_block_stop, unknown events

    def _end(self) -> bytes:
        if self.done:
            return b""
        self.done = True
        out = self._role() + self._chunk({}, self.finish_reason or "stop")
        if self.include_usage:
            usage = translate.anthropic_usage_to_openai(
                {**self.input_usage, "output_tokens": self.output_tokens}
            )
            out += sse(
                {
                    "id": self.id,
                    "object": "chat.completion.chunk",
                    "created": self.created,
                    "model": self.model,
                    "choices": [],
                    "usage": usage,
                }
            )
        return out + b"data: [DONE]\n\n"

    def on_end(self) -> bytes:
        return b"" if self.done or not self.sent_role else self._end()


class OpenAIToAnthropic(_SseTranslator):
    """OpenAI chunks in, Anthropic message events out."""

    def __init__(self, model: str) -> None:
        super().__init__()
        self.model = model
        self.id = "msg_" + translate.new_id("")
        self.started = False
        self.block: tuple[str, int] | None = None  # (kind, openai tool index) of the open block
        self.block_count = 0
        self.stop_reason: str | None = None
        self.usage: dict[str, Any] = {}
        self.done = False

    def _start(self) -> bytes:
        if self.started:
            return b""
        self.started = True
        return sse(
            {
                "type": "message_start",
                "message": {
                    "id": self.id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
            },
            "message_start",
        )

    def _close(self) -> bytes:
        if self.block is None:
            return b""
        self.block = None
        index = self.block_count - 1
        return sse({"type": "content_block_stop", "index": index}, "content_block_stop")

    def _open(self, kind: str, tool: int, block: dict[str, Any]) -> bytes:
        out = self._close()
        out += sse(
            {"type": "content_block_start", "index": self.block_count, "content_block": block},
            "content_block_start",
        )
        self.block = (kind, tool)
        self.block_count += 1
        return out

    def _delta(self, delta: dict[str, Any]) -> bytes:
        return sse(
            {"type": "content_block_delta", "index": self.block_count - 1, "delta": delta},
            "content_block_delta",
        )

    def on_data(self, data: bytes) -> bytes:
        if data.strip() == b"[DONE]":
            return self._end()
        try:
            chunk = json.loads(data)
        except ValueError:
            return b""
        if not isinstance(chunk, dict):
            return b""
        if "error" in chunk and not chunk.get("choices"):
            self.done = True
            error = chunk["error"]
            message = translate.error_message(chunk)
            kind = error.get("type") if isinstance(error, dict) else None
            return sse(
                {"type": "error", "error": {"type": kind or "api_error", "message": message}},
                "error",
            )
        out = self._start()
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            self.usage = translate.openai_usage_to_anthropic(usage)
        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return out
        choice = choices[0]
        delta = choice.get("delta") or {}
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if isinstance(reasoning, str) and reasoning:
            if self.block is None or self.block[0] != "thinking":
                out += self._open(
                    "thinking", -1, {"type": "thinking", "thinking": "", "signature": ""}
                )
            out += self._delta({"type": "thinking_delta", "thinking": reasoning})
        text = delta.get("content")
        if isinstance(text, str) and text:
            if self.block is None or self.block[0] != "text":
                out += self._open("text", -1, {"type": "text", "text": ""})
            out += self._delta({"type": "text_delta", "text": text})
        for call in delta.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            index = call.get("index", 0)
            function = call.get("function") or {}
            if self.block is None or self.block != ("tool", index):
                out += self._open(
                    "tool",
                    index,
                    {
                        "type": "tool_use",
                        "id": call.get("id") or translate.new_id("toolu_"),
                        "name": function.get("name", ""),
                        "input": {},
                    },
                )
            if function.get("arguments"):
                out += self._delta(
                    {"type": "input_json_delta", "partial_json": function["arguments"]}
                )
        reason = choice.get("finish_reason")
        if reason:
            self.stop_reason = translate.FINISH_TO_ANTHROPIC.get(reason, "end_turn")
        return out

    def _end(self) -> bytes:
        if self.done:
            return b""
        self.done = True
        out = self._start() + self._close()
        usage = self.usage or {"input_tokens": 0, "output_tokens": 0}
        out += sse(
            {
                "type": "message_delta",
                "delta": {"stop_reason": self.stop_reason or "end_turn", "stop_sequence": None},
                "usage": usage,
            },
            "message_delta",
        )
        return out + sse({"type": "message_stop"}, "message_stop")

    def on_end(self) -> bytes:
        return b"" if self.done or not self.started else self._end()


def ndjson(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, separators=(",", ":")).encode() + b"\n"


class Chain(Translator):
    """``first`` then ``second``: for client/upstream pairs that need two translations."""

    def __init__(self, first: Translator, second: Translator) -> None:
        self._first = first
        self._second = second

    def feed(self, chunk: bytes) -> bytes:
        return self._second.feed(self._first.feed(chunk))

    def finish(self) -> bytes:
        return self._second.feed(self._first.finish()) + self._second.finish()


class OpenAIToOllama(_SseTranslator):
    """OpenAI chunks in, Ollama NDJSON out (``mode``: ``chat`` or ``generate``)."""

    def __init__(self, model: str, mode: str) -> None:
        super().__init__()
        self.model = model
        self.mode = mode
        self.calls: dict[int, dict[str, Any]] = {}
        self.finish_reason: str | None = None
        self.usage: Any = None
        self.done = False

    def on_data(self, data: bytes) -> bytes:
        if data.strip() == b"[DONE]":
            return self._end()
        try:
            parsed = json.loads(data)
        except ValueError:
            return b""
        if not isinstance(parsed, dict):
            return b""
        if "error" in parsed and not parsed.get("choices"):
            self.done = True
            return ndjson({"error": translate.error_message(parsed)})
        if isinstance(parsed.get("usage"), dict):
            self.usage = parsed["usage"]
        choices = parsed.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return b""
        choice = choices[0]
        delta = choice.get("delta") or {}
        reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
        text = delta.get("content") or ""
        for call in delta.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            entry = self.calls.setdefault(
                call.get("index", 0), {"id": call.get("id"), "name": "", "arguments": ""}
            )
            function = call.get("function") or {}
            entry["name"] += function.get("name") or ""
            entry["arguments"] += function.get("arguments") or ""
        if choice.get("finish_reason"):
            self.finish_reason = choice["finish_reason"]
        if not text and not reasoning:
            return b""
        return ndjson(ollama.chunk(self.model, self.mode, text=text, thinking=reasoning))

    def _end(self) -> bytes:
        if self.done:
            return b""
        self.done = True
        out = b""
        if self.calls and self.mode == "chat":
            calls = [
                ollama.tool_call_to_ollama(
                    {
                        "id": c["id"],
                        "function": {"name": c["name"], "arguments": c["arguments"]},
                    }
                )
                for _, c in sorted(self.calls.items())
            ]
            piece = ollama.chunk(self.model, self.mode)
            piece["message"]["tool_calls"] = calls
            out += ndjson(piece)
        final = ollama.chunk(self.model, self.mode, done=True)
        final["done_reason"] = ollama.done_reason(self.finish_reason)
        final.update(ollama.usage_fields(self.usage))
        return out + ndjson(final)

    def on_end(self) -> bytes:
        return self._end()
