"""OpenAI chat-completions <-> Anthropic Messages, for requests, replies and errors.

Translation is strict by default: a feature that cannot be carried across is rejected with a
clear 400 instead of being silently dropped (``adapters.strict: false`` relaxes that).
"""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

from ..core.errors import ProxyError

_DATA_URI = re.compile(r"^data:([^;,]+);base64,(.*)$", re.DOTALL)

FINISH_TO_OPENAI = {
    "end_turn": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
    "stop_sequence": "stop",
    "pause_turn": "stop",
    "refusal": "content_filter",
}
FINISH_TO_ANTHROPIC = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "refusal",
}
ANTHROPIC_ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "request_too_large",
    429: "rate_limit_error",
    529: "overloaded_error",
}


class Problems:
    """Collects what could not be translated so the client gets one complete message."""

    def __init__(self, strict: bool) -> None:
        self.strict = strict
        self.items: list[str] = []

    def reject(self, what: str) -> None:
        """Something that cannot be translated: an error when strict, silently dropped otherwise."""
        if self.strict:
            self.items.append(what)

    def always(self, what: str) -> None:
        self.items.append(what)

    def raise_if_any(self, source: str, target: str) -> None:
        if self.items:
            raise ProxyError(
                400,
                f"This request uses features that cannot be translated from {source} to {target}: "
                + "; ".join(self.items)
                + (". Set adapters.strict: false to drop them instead." if self.strict else "."),
                code="unsupported_feature",
            )


def new_id(prefix: str) -> str:
    return prefix + uuid.uuid4().hex[:24]


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b["text"] for b in content if isinstance(b, dict) and isinstance(b.get("text"), str)
        )
    return ""


# =========================================================== OpenAI -> Anthropic

_OPENAI_IGNORED = {"stream_options", "store", "metadata", "service_tier", "user", "model"}
_OPENAI_HANDLED = {
    "messages", "stream", "max_tokens", "max_completion_tokens", "temperature", "top_p", "stop",
    "tools", "tool_choice", "parallel_tool_calls", "top_k", "thinking",
}  # fmt: skip


def _openai_image(url: str, problems: Problems) -> dict[str, Any] | None:
    match = _DATA_URI.match(url)
    if match:
        return {
            "type": "image",
            "source": {"type": "base64", "media_type": match.group(1), "data": match.group(2)},
        }
    if url.startswith(("http://", "https://")):
        return {"type": "image", "source": {"type": "url", "url": url}}
    problems.always("an image that is neither a data: URI nor an http(s) URL")
    return None


def _openai_blocks(content: Any, problems: Problems) -> list[dict[str, Any]]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    blocks: list[dict[str, Any]] = []
    for part in content if isinstance(content, list) else []:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "text":
            if part.get("text"):
                blocks.append({"type": "text", "text": part["text"]})
        elif kind == "image_url":
            image = part.get("image_url")
            url = image.get("url") if isinstance(image, dict) else image
            block = _openai_image(url, problems) if isinstance(url, str) else None
            if block:
                blocks.append(block)
        else:
            problems.always(f"content part of type {kind!r}")
    return blocks


def _merge(messages: list[dict[str, Any]], role: str, blocks: list[dict[str, Any]]) -> None:
    """Append a turn, merging with the previous one if it has the same role."""
    if not blocks:
        return
    if messages and messages[-1]["role"] == role:
        messages[-1]["content"].extend(blocks)
    else:
        messages.append({"role": role, "content": list(blocks)})


def openai_to_anthropic(
    body: dict[str, Any], *, default_max_tokens: int, strict: bool
) -> dict[str, Any]:
    problems = Problems(strict)
    for name, value in body.items():
        if name in _OPENAI_IGNORED or name in _OPENAI_HANDLED:
            continue
        if name == "n" and value in (None, 1):
            continue
        if name == "response_format" and (value is None or value.get("type") == "text"):
            continue
        if name in ("presence_penalty", "frequency_penalty") and not value:
            continue
        if name in ("logprobs", "parallel_tool_calls") and not value:
            continue
        if name in ("seed", "logit_bias", "top_logprobs", "stop_sequences") and value is None:
            continue
        if name == "n":
            problems.always("n > 1 (several completions per request)")
        else:
            problems.reject(f"the {name!r} parameter")

    system: list[dict[str, Any]] = []
    messages: list[dict[str, Any]] = []
    for message in body.get("messages") or []:
        if not isinstance(message, dict):
            continue
        role, content = message.get("role"), message.get("content")
        if role in ("system", "developer"):
            system.extend(_openai_blocks(content, problems))
        elif role == "user":
            _merge(messages, "user", _openai_blocks(content, problems))
        elif role == "assistant":
            blocks = _openai_blocks(content, problems)
            for call in message.get("tool_calls") or []:
                function = call.get("function", {}) if isinstance(call, dict) else {}
                try:
                    arguments = json.loads(function.get("arguments") or "{}")
                except ValueError:
                    problems.always("a tool call whose arguments are not valid JSON")
                    arguments = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.get("id") or new_id("toolu_"),
                        "name": function.get("name", ""),
                        "input": arguments if isinstance(arguments, dict) else {},
                    }
                )
            if message.get("function_call"):
                problems.always("the legacy function_call field (use tool_calls)")
            _merge(messages, "assistant", blocks)
        elif role == "tool":
            result = _text_of(content) if not isinstance(content, str) else content
            _merge(
                messages,
                "user",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": message.get("tool_call_id", ""),
                        "content": result,
                    }
                ],
            )
        elif role == "function":
            problems.always("the legacy 'function' message role (use tool)")
        else:
            problems.always(f"a message with role {role!r}")

    out: dict[str, Any] = {
        "max_tokens": body.get("max_completion_tokens")
        or body.get("max_tokens")
        or default_max_tokens,
        "messages": messages,
    }
    if system:
        out["system"] = system
    if body.get("stream") is True:
        out["stream"] = True
    if isinstance(body.get("temperature"), int | float):
        out["temperature"] = min(max(float(body["temperature"]), 0.0), 1.0)
    for name in ("top_p", "top_k", "thinking"):
        if body.get(name) is not None:
            out[name] = body[name]
    stop = body.get("stop")
    if isinstance(stop, str):
        out["stop_sequences"] = [stop]
    elif isinstance(stop, list) and stop:
        out["stop_sequences"] = [s for s in stop if isinstance(s, str)]
    if isinstance(body.get("user"), str):
        out["metadata"] = {"user_id": body["user"]}

    tools = []
    for tool in body.get("tools") or []:
        function = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(function, dict) or tool.get("type") != "function":
            problems.always(
                f"a tool of type {tool.get('type') if isinstance(tool, dict) else tool!r}"
            )
            continue
        tools.append(
            {
                "name": function.get("name", ""),
                **({"description": function["description"]} if function.get("description") else {}),
                "input_schema": function.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    if tools:
        out["tools"] = tools
        choice = _openai_tool_choice(
            body.get("tool_choice"), body.get("parallel_tool_calls"), problems
        )
        if choice:
            out["tool_choice"] = choice
    problems.raise_if_any("OpenAI", "Anthropic")
    return out


def _openai_tool_choice(choice: Any, parallel: Any, problems: Problems) -> dict[str, Any] | None:
    result: dict[str, Any] | None
    if choice in (None, "auto"):
        result = {"type": "auto"} if parallel is False else None
    elif choice == "required":
        result = {"type": "any"}
    elif choice == "none":
        return {"type": "none"}
    elif isinstance(choice, dict) and choice.get("type") == "function":
        result = {"type": "tool", "name": choice.get("function", {}).get("name", "")}
    else:
        problems.always("this tool_choice value")
        return None
    if parallel is False and result is not None:
        result["disable_parallel_tool_use"] = True
    return result


# =========================================================== Anthropic -> OpenAI

_ANTHROPIC_IGNORED = {"service_tier", "model", "metadata"}
_ANTHROPIC_HANDLED = {
    "messages", "system", "max_tokens", "stream", "temperature", "top_p", "top_k",
    "stop_sequences", "tools", "tool_choice", "thinking",
}  # fmt: skip


def _anthropic_content_to_openai(blocks: Any, problems: Problems) -> list[dict[str, Any]]:
    """Text and image blocks as OpenAI content parts."""
    if isinstance(blocks, str):
        return [{"type": "text", "text": blocks}] if blocks else []
    parts: list[dict[str, Any]] = []
    for block in blocks if isinstance(blocks, list) else []:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == "text":
            if block.get("text"):
                parts.append({"type": "text", "text": block["text"]})
        elif kind == "image":
            source = block.get("source", {})
            if source.get("type") == "base64":
                url = f"data:{source.get('media_type')};base64,{source.get('data')}"
            elif source.get("type") == "url":
                url = source.get("url", "")
            else:
                problems.always(f"an image with source type {source.get('type')!r}")
                continue
            parts.append({"type": "image_url", "image_url": {"url": url}})
        elif kind in ("thinking", "redacted_thinking"):
            continue  # earlier reasoning cannot be replayed to an OpenAI-style server
        elif kind not in ("tool_use", "tool_result"):
            problems.always(f"a content block of type {kind!r}")
    return parts


def _collapse(parts: list[dict[str, Any]]) -> Any:
    """A plain string when the parts are only text (the most widely supported form)."""
    if all(p["type"] == "text" for p in parts):
        return "\n\n".join(p["text"] for p in parts) if parts else ""
    return parts


def anthropic_to_openai(body: dict[str, Any], *, strict: bool) -> dict[str, Any]:
    problems = Problems(strict)
    for name, value in body.items():
        if name in _ANTHROPIC_IGNORED or name in _ANTHROPIC_HANDLED:
            continue
        if value is not None:
            problems.reject(f"the {name!r} parameter")
    thinking = body.get("thinking")
    if isinstance(thinking, dict) and thinking.get("type") == "enabled":
        problems.reject("extended thinking")

    messages: list[dict[str, Any]] = []
    system = body.get("system")
    system_parts = _anthropic_content_to_openai(system, problems)
    if system_parts:
        messages.append({"role": "system", "content": _collapse(system_parts)})

    for message in body.get("messages") or []:
        if not isinstance(message, dict):
            continue
        role, content = message.get("role"), message.get("content")
        blocks = content if isinstance(content, list) else []
        if role == "user":
            for block in blocks:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    inner = block.get("content")
                    if isinstance(inner, list) and any(
                        isinstance(b, dict) and b.get("type") == "image" for b in inner
                    ):
                        problems.reject("an image inside a tool result")
                    text = inner if isinstance(inner, str) else _text_of(inner)
                    if block.get("is_error") and text:
                        text = f"Error: {text}"
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": block.get("tool_use_id", ""),
                            "content": text,
                        }
                    )
            parts = _anthropic_content_to_openai(content, problems)
            if parts:
                messages.append({"role": "user", "content": _collapse(parts)})
        elif role == "assistant":
            parts = _anthropic_content_to_openai(content, problems)
            entry: dict[str, Any] = {"role": "assistant", "content": _collapse(parts) or None}
            calls = [
                {
                    "id": b.get("id") or new_id("call_"),
                    "type": "function",
                    "function": {
                        "name": b.get("name", ""),
                        "arguments": json.dumps(b.get("input", {})),
                    },
                }
                for b in blocks
                if isinstance(b, dict) and b.get("type") == "tool_use"
            ]
            if calls:
                entry["tool_calls"] = calls
            if entry["content"] or calls:
                messages.append(entry)
        else:
            problems.always(f"a message with role {role!r}")

    out: dict[str, Any] = {"messages": messages}
    if body.get("stream") is True:
        out["stream"] = True
    if body.get("max_tokens") is not None:
        out["max_tokens"] = body["max_tokens"]
    for name in ("temperature", "top_p", "top_k"):
        if body.get(name) is not None:
            out[name] = body[name]
    if body.get("stop_sequences"):
        out["stop"] = body["stop_sequences"]
    user = (
        (body.get("metadata") or {}).get("user_id")
        if isinstance(body.get("metadata"), dict)
        else None
    )
    if isinstance(user, str):
        out["user"] = user

    tools = []
    for tool in body.get("tools") or []:
        if not isinstance(tool, dict) or tool.get("type") not in (None, "custom"):
            problems.always(
                f"the server tool {tool.get('type') if isinstance(tool, dict) else tool!r}"
            )
            continue
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": tool.get("name", ""),
                    **({"description": tool["description"]} if tool.get("description") else {}),
                    "parameters": tool.get("input_schema") or {"type": "object", "properties": {}},
                },
            }
        )
    if tools:
        out["tools"] = tools
        choice = body.get("tool_choice")
        if isinstance(choice, dict):
            kind = choice.get("type")
            if kind == "any":
                out["tool_choice"] = "required"
            elif kind == "none":
                out["tool_choice"] = "none"
            elif kind == "tool":
                out["tool_choice"] = {
                    "type": "function",
                    "function": {"name": choice.get("name", "")},
                }
            elif kind == "auto":
                out["tool_choice"] = "auto"
            if choice.get("disable_parallel_tool_use"):
                out["parallel_tool_calls"] = False
    problems.raise_if_any("Anthropic", "OpenAI")
    return out


# ================================================================ JSON replies


def anthropic_usage_to_openai(usage: Any) -> dict[str, Any]:
    usage = usage if isinstance(usage, dict) else {}
    cache_read = usage.get("cache_read_input_tokens") or 0
    cache_write = usage.get("cache_creation_input_tokens") or 0
    prompt = (usage.get("input_tokens") or 0) + cache_read + cache_write
    completion = usage.get("output_tokens") or 0
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": cache_read},
    }


def anthropic_message_to_openai(message: dict[str, Any]) -> dict[str, Any]:
    text, reasoning, calls = [], [], []
    for block in message.get("content") or []:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == "text":
            text.append(block.get("text", ""))
        elif kind == "thinking":
            reasoning.append(block.get("thinking", ""))
        elif kind == "tool_use":
            calls.append(
                {
                    "id": block.get("id", ""),
                    "type": "function",
                    "function": {
                        "name": block.get("name", ""),
                        "arguments": json.dumps(block.get("input", {})),
                    },
                }
            )
    reply: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(text) if text or not calls else None,
    }
    if reasoning:
        reply["reasoning_content"] = "".join(reasoning)
    if calls:
        reply["tool_calls"] = calls
    return {
        "id": "chatcmpl-" + str(message.get("id", new_id(""))).removeprefix("msg_"),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": message.get("model", ""),
        "choices": [
            {
                "index": 0,
                "message": reply,
                "finish_reason": FINISH_TO_OPENAI.get(message.get("stop_reason") or "", "stop"),
            }
        ],
        "usage": anthropic_usage_to_openai(message.get("usage")),
    }


def openai_usage_to_anthropic(usage: Any) -> dict[str, Any]:
    usage = usage if isinstance(usage, dict) else {}
    details = usage.get("prompt_tokens_details")
    cached = details.get("cached_tokens", 0) if isinstance(details, dict) else 0
    return {
        "input_tokens": max((usage.get("prompt_tokens") or 0) - (cached or 0), 0),
        "output_tokens": usage.get("completion_tokens") or 0,
        "cache_read_input_tokens": cached or 0,
        "cache_creation_input_tokens": 0,
    }


def openai_response_to_anthropic(response: dict[str, Any], model: str) -> dict[str, Any]:
    choice = (response.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content: list[dict[str, Any]] = []
    text = message.get("content")
    if isinstance(text, str) and text:
        content.append({"type": "text", "text": text})
    for call in message.get("tool_calls") or []:
        function = call.get("function", {})
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except ValueError:
            arguments = {}
        content.append(
            {
                "type": "tool_use",
                "id": call.get("id") or new_id("toolu_"),
                "name": function.get("name", ""),
                "input": arguments if isinstance(arguments, dict) else {},
            }
        )
    return {
        "id": "msg_" + str(response.get("id", new_id(""))).removeprefix("chatcmpl-"),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content or [{"type": "text", "text": ""}],
        "stop_reason": FINISH_TO_ANTHROPIC.get(choice.get("finish_reason") or "", "end_turn"),
        "stop_sequence": None,
        "usage": openai_usage_to_anthropic(response.get("usage")),
    }


# ==================================================================== errors


def anthropic_error_type(status: int) -> str:
    return ANTHROPIC_ERROR_TYPES.get(status, "api_error")


def anthropic_error_body(status: int, message: str) -> dict[str, Any]:
    return {"type": "error", "error": {"type": anthropic_error_type(status), "message": message}}


def error_message(body: Any) -> str:
    """The human message out of an OpenAI-, Anthropic- or plain-string-shaped error body."""
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err.get("type") or "upstream error")
        if isinstance(err, str):
            return err
        if isinstance(body.get("message"), str):
            return body["message"]
    return "upstream error"


def anthropic_error_to_openai(status: int, body: Any) -> dict[str, Any]:
    kind = None
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        kind = body["error"].get("type")
    return {
        "error": {
            "message": error_message(body),
            "type": kind or "api_error",
            "param": None,
            "code": None,
        }
    }


def openai_error_to_anthropic(status: int, body: Any) -> dict[str, Any]:
    return anthropic_error_body(status, error_message(body))
