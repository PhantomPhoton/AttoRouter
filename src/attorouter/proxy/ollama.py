"""Ollama's native API <-> OpenAI-shaped requests and replies.

Used when an Ollama client (Home Assistant, editors, ...) talks to an upstream that is not
Ollama. Like the Anthropic adapter it is strict by default: something with no OpenAI
equivalent is rejected with a clear 400 rather than silently dropped.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from .translate import Problems, error_message, new_id

CHAT = "/api/chat"
GENERATE = "/api/generate"
EMBED = "/api/embed"
EMBEDDINGS = "/api/embeddings"
OLLAMA_SUFFIXES = (CHAT, GENERATE, EMBED, EMBEDDINGS)

#: Ollama options that map one-to-one onto an OpenAI parameter.
_DIRECT_OPTIONS = ("temperature", "top_p", "seed", "presence_penalty", "frequency_penalty")
#: Options that only tune how the server runs the model: dropping them changes no output.
_RUNTIME_OPTIONS = {
    "num_ctx", "num_thread", "num_gpu", "num_batch", "num_keep", "main_gpu", "low_vram",
    "use_mmap", "use_mlock", "numa", "vocab_only",
}  # fmt: skip
_IGNORED_FIELDS = {"model", "keep_alive", "truncate"}
_CHAT_FIELDS = {"messages", "stream", "tools", "format", "options", "think"}
_GENERATE_FIELDS = {
    "prompt", "system", "images", "stream", "format", "options", "think",
}  # fmt: skip
_GENERATE_UNSUPPORTED = ("suffix", "template", "context", "raw")


def now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _sniff_media_type(data: str) -> str:
    for prefix, media in (("/9j/", "jpeg"), ("iVBOR", "png"), ("R0lGOD", "gif"), ("UklGR", "webp")):
        if data.startswith(prefix):
            return f"image/{media}"
    return "image/png"


def _data_url(image: str) -> str:
    if image.startswith("data:"):
        return image
    return f"data:{_sniff_media_type(image)};base64,{image}"


def _options(options: Any, payload: dict[str, Any], problems: Problems) -> None:
    if options is None:
        return
    if not isinstance(options, dict):
        problems.always("options that are not an object")
        return
    for key, value in options.items():
        if key in _DIRECT_OPTIONS:
            payload[key] = value
        elif key == "num_predict":
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                payload["max_tokens"] = value
        elif key == "stop":
            payload["stop"] = value
        elif key not in _RUNTIME_OPTIONS:
            problems.reject(f"option {key!r}")


def _format(value: Any, payload: dict[str, Any], problems: Problems) -> None:
    if value in (None, ""):
        return
    if value == "json":
        payload["response_format"] = {"type": "json_object"}
    elif isinstance(value, dict):
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": value},
        }
    else:
        problems.always(f"format {value!r}")


def _think(value: Any, payload: dict[str, Any], problems: Problems) -> None:
    if value in (None, False):
        return
    if value in ("low", "medium", "high"):
        payload["reasoning_effort"] = value
    else:
        problems.reject("think")


def _with_images(text: str, images: Any) -> Any:
    pictures = [i for i in images if isinstance(i, str)] if isinstance(images, list) else []
    if not pictures:
        return text
    parts: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
    parts += [{"type": "image_url", "image_url": {"url": _data_url(i)}} for i in pictures]
    return parts


def _chat_messages(messages: Any, problems: Problems) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    pending: list[tuple[str, str]] = []  # (id, name) of tool calls still waiting for a result
    for message in messages if isinstance(messages, list) else []:
        if not isinstance(message, dict):
            problems.always("a message that is not an object")
            continue
        role = message.get("role")
        content = message.get("content")
        content = content if isinstance(content, str) else ""
        if role == "tool":
            name = message.get("tool_name")
            call_id = None
            for index, (pending_id, pending_name) in enumerate(pending):
                if name is None or pending_name == name:
                    call_id = pending_id
                    del pending[index]
                    break
            out.append(
                {"role": "tool", "tool_call_id": call_id or new_id("call_"), "content": content}
            )
            continue
        entry: dict[str, Any] = {
            "role": role,
            "content": _with_images(content, message.get("images")),
        }
        calls = message.get("tool_calls")
        if role == "assistant" and isinstance(calls, list) and calls:
            tool_calls = []
            for call in calls:
                function = call.get("function") if isinstance(call, dict) else None
                if not isinstance(function, dict):
                    continue
                call_id = call.get("id") or new_id("call_")
                arguments = function.get("arguments", {})
                name = function.get("name", "")
                tool_calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": arguments
                            if isinstance(arguments, str)
                            else json.dumps(arguments),
                        },
                    }
                )
                pending.append((call_id, name))
            entry["tool_calls"] = tool_calls
            if not content:
                entry["content"] = None
        out.append(entry)
    return out


def to_openai(suffix: str, body: dict[str, Any], *, strict: bool) -> tuple[str, dict[str, Any]]:
    """The OpenAI path (after ``/v1``) and request body equivalent to an Ollama request."""
    problems = Problems(strict)
    payload: dict[str, Any] = {}
    if suffix == CHAT:
        openai_suffix = "/chat/completions"
        payload["messages"] = _chat_messages(body.get("messages"), problems)
        payload["stream"] = body.get("stream") is not False
        if body.get("tools"):
            payload["tools"] = body["tools"]
        known = _CHAT_FIELDS
    elif suffix == GENERATE:
        openai_suffix = "/chat/completions"
        messages = []
        if isinstance(body.get("system"), str) and body["system"]:
            messages.append({"role": "system", "content": body["system"]})
        prompt = body.get("prompt")
        messages.append(
            {
                "role": "user",
                "content": _with_images(
                    prompt if isinstance(prompt, str) else "", body.get("images")
                ),
            }
        )
        payload["messages"] = messages
        payload["stream"] = body.get("stream") is not False
        for name in _GENERATE_UNSUPPORTED:
            if body.get(name) not in (None, "", False, []):
                problems.always(f"field {name!r}")
        known = _GENERATE_FIELDS
    elif suffix in (EMBED, EMBEDDINGS):
        openai_suffix = "/embeddings"
        source = "prompt" if suffix == EMBEDDINGS else "input"
        payload["input"] = body.get(source)
        if body.get("dimensions") is not None:
            payload["dimensions"] = body["dimensions"]
        problems.raise_if_any("Ollama", "OpenAI")
        return openai_suffix, payload
    else:  # pragma: no cover (callers only pass the four suffixes above)
        raise ValueError(suffix)
    _options(body.get("options"), payload, problems)
    _format(body.get("format"), payload, problems)
    _think(body.get("think"), payload, problems)
    for name in body:
        if name not in known and name not in _IGNORED_FIELDS and name not in _GENERATE_UNSUPPORTED:
            problems.reject(f"field {name!r}")
    problems.raise_if_any("Ollama", "OpenAI")
    return openai_suffix, payload


# ------------------------------------------------------------------ replies


def done_reason(finish_reason: Any) -> str:
    return "length" if finish_reason == "length" else "stop"


def usage_fields(usage: Any) -> dict[str, int]:
    if not isinstance(usage, dict):
        return {}
    out = {}
    if isinstance(usage.get("prompt_tokens"), int):
        out["prompt_eval_count"] = usage["prompt_tokens"]
    if isinstance(usage.get("completion_tokens"), int):
        out["eval_count"] = usage["completion_tokens"]
    return out


def tool_call_to_ollama(call: dict[str, Any]) -> dict[str, Any]:
    function = call.get("function") or {}
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except ValueError:
            arguments = {"_raw": arguments}
    return {
        "id": call.get("id") or new_id("call_"),
        "function": {"name": function.get("name", ""), "arguments": arguments or {}},
    }


def chunk(model: str, mode: str, *, text: str = "", thinking: str = "", done: bool = False) -> dict:
    """One streamed/final object; ``mode`` is ``chat`` or ``generate``."""
    out: dict[str, Any] = {"model": model, "created_at": now()}
    if mode == "chat":
        message: dict[str, Any] = {"role": "assistant", "content": text}
        if thinking:
            message["thinking"] = thinking
        out["message"] = message
    else:
        out["response"] = text
        if thinking:
            out["thinking"] = thinking
    out["done"] = done
    return out


def chat_to_ollama(reply: dict[str, Any], model: str, mode: str) -> dict[str, Any]:
    choices = reply.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices else {}
    message = choice.get("message") or {}
    text = message.get("content")
    thinking = message.get("reasoning_content") or message.get("reasoning") or ""
    out = chunk(
        model,
        mode,
        text=text if isinstance(text, str) else "",
        thinking=thinking if isinstance(thinking, str) else "",
        done=True,
    )
    calls = message.get("tool_calls")
    if mode == "chat" and isinstance(calls, list) and calls:
        out["message"]["tool_calls"] = [
            tool_call_to_ollama(c) for c in calls if isinstance(c, dict)
        ]
    out["done_reason"] = done_reason(choice.get("finish_reason"))
    out.update(usage_fields(reply.get("usage")))
    return out


def embeddings_to_ollama(reply: dict[str, Any], model: str, *, legacy: bool) -> dict[str, Any]:
    data = reply.get("data")
    items = sorted(
        (d for d in data if isinstance(d, dict)) if isinstance(data, list) else [],
        key=lambda d: d.get("index", 0),
    )
    vectors = [d.get("embedding", []) for d in items]
    if legacy:
        return {"embedding": vectors[0] if vectors else []}
    out: dict[str, Any] = {"model": model, "embeddings": vectors}
    usage = usage_fields(reply.get("usage"))
    if "prompt_eval_count" in usage:
        out["prompt_eval_count"] = usage["prompt_eval_count"]
    return out


def error_to_ollama(status: int, body: Any) -> dict[str, Any]:
    return {"error": error_message(body)}
