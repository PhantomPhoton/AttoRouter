"""Context-window fit: how many tokens does a request need, and which members can take it."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from .tokens import Tokenizers

#: Tokens the server's chat template adds around every message.
PER_MESSAGE_OVERHEAD = 4
#: Flat allowance per image part; we never decode images.
IMAGE_ALLOWANCE = 1000
#: Added once per chat request (template preamble / generation prompt).
CHAT_OVERHEAD = 8

Prompt = tuple[list[str], int]  # (text chunks to tokenize, fixed extra tokens)


@dataclass
class Assessment:
    """What a request needs, per upstream that declares a context window."""

    output: int = 0
    #: raw prompt token count (before margin / reserved output); used by the monitor early
    prompt: int | None = None
    #: upstream name -> prompt tokens needed (prompt * (1 + margin); output reserved in the room)
    needs: dict[str, int] = field(default_factory=dict)
    #: upstream names whose input room is too small for the request
    too_small: dict[str, tuple[int, int]] = field(
        default_factory=dict
    )  # name -> (input room, need)
    #: capabilities the request cannot be served without (tools, vision, audio)
    required: frozenset[str] = frozenset()
    #: upstream names known to lack some required capability -> the ones they lack
    lacking: dict[str, frozenset[str]] = field(default_factory=dict)
    #: upstream names known to have every required capability (the rest are unconfirmed)
    confirmed: frozenset[str] = frozenset()

    def fits(self, upstream: str, context: int | None) -> bool:
        if upstream in self.lacking:
            return False
        need = self.needs.get(upstream)
        return context is None or need is None or need <= context

    def skipped_notes(self) -> list[str]:
        notes = [
            f"{name} (input {ctx} < ~{need} needed)"
            for name, (ctx, need) in sorted(self.too_small.items())
        ]
        notes += [
            f"{name} (no {', '.join(sorted(missing))})"
            for name, missing in sorted(self.lacking.items())
        ]
        return notes


def _ollama_images(holder: dict[str, Any]) -> int:
    images = holder.get("images")
    return IMAGE_ALLOWANCE * len(images) if isinstance(images, list) else 0


#: Content parts whose text lives under one key: the part type -> that key.
_TEXT_PARTS = {
    "text": "text",
    "input_text": "text",
    "output_text": "text",
    "reasoning_text": "text",
    "summary_text": "text",
    "refusal": "refusal",
}
_IMAGE_PARTS = ("image_url", "image", "input_image", "computer_screenshot")
#: Where a chat message may carry the model's earlier reasoning. Clients often send the same
#: reasoning under more than one of these, so only the first one present is counted.
_REASONING_FIELDS = ("reasoning_content", "reasoning", "thinking", "reasoning_details")


def _content_chunks(content: Any, chunks: list[str]) -> int:
    """Collect text from a message ``content``; return the fixed extra tokens (images)."""
    if isinstance(content, str):
        chunks.append(content)
        return 0
    extra = 0
    if isinstance(content, list):
        for part in content:
            if isinstance(part, str):
                chunks.append(part)
            elif isinstance(part, dict):
                kind = part.get("type")
                key = _TEXT_PARTS.get(kind) if isinstance(kind, str) else None
                if key is not None and isinstance(part.get(key), str):
                    chunks.append(part[key])
                elif kind == "thinking" and isinstance(part.get("thinking", part.get("text")), str):
                    chunks.append(part.get("thinking", part.get("text")))
                elif kind in _IMAGE_PARTS:
                    extra += IMAGE_ALLOWANCE
                else:
                    chunks.append(json.dumps(part, ensure_ascii=False))
    elif content is not None:
        chunks.append(json.dumps(content, ensure_ascii=False))
    return extra


def _reasoning_chunks(value: Any, chunks: list[str]) -> bool:
    """Collect replayed reasoning from a string, a reasoning object or a list of details.

    Opaque encrypted reasoning is skipped: its length says nothing about the tokens it holds.
    Returns whether anything was collected."""
    before = len(chunks)
    if isinstance(value, str):
        if value:
            chunks.append(value)
    elif isinstance(value, list):
        for item in value:
            _reasoning_chunks(item, chunks)
    elif isinstance(value, dict):
        kind = value.get("type")
        if isinstance(kind, str) and "encrypted" in kind:
            return False
        for key in ("text", "thinking", "summary", "content"):
            if value.get(key) is not None:
                _reasoning_chunks(value[key], chunks)
                break
    return len(chunks) > before


def _message_reasoning(message: dict[str, Any], chunks: list[str]) -> None:
    """The earlier reasoning a chat message replays, counted once."""
    content = message.get("content")
    if isinstance(content, list) and any(
        isinstance(part, dict) and part.get("type") in ("thinking", "reasoning_text")
        for part in content
    ):
        return  # already counted with the content
    for name in _REASONING_FIELDS:
        if _reasoning_chunks(message.get(name), chunks):
            return


def _tool_output(output: Any, chunks: list[str]) -> int:
    """A Responses tool result: text, a list of content parts, or a structured result."""
    if isinstance(output, dict):
        kind = output.get("type")
        if kind in _IMAGE_PARTS:
            return IMAGE_ALLOWANCE
        found = False
        for key in ("text", "stdout", "stderr", "output", "content"):
            if isinstance(output.get(key), str):
                chunks.append(output[key])
                found = True
        if not found:
            chunks.append(json.dumps(output, ensure_ascii=False))
        return 0
    if isinstance(output, list):
        extra = 0
        for part in output:
            if isinstance(part, dict) and "type" not in part:
                extra += _tool_output(part, chunks)  # e.g. a shell result's stdout / stderr
            else:
                extra += _content_chunks([part], chunks)
        return extra
    return _content_chunks(output, chunks)


def _is_tool_block(block: Any) -> bool:
    return isinstance(block, dict) and block.get("type") in ("tool_use", "tool_result")


def _token_ids_or_text(value: Any, chunks: list[str]) -> int:
    """For ``prompt`` / ``input`` which may be text, a list of texts, or token ids."""
    if isinstance(value, str):
        chunks.append(value)
        return 0
    if isinstance(value, list):
        extra = 0
        for item in value:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, int):
                extra += 1
            elif isinstance(item, list):
                extra += _token_ids_or_text(item, chunks)
        return extra
    return 0


def extract_prompt(suffix: str, body: dict[str, Any]) -> Prompt:
    chunks: list[str] = []
    extra = 0
    if suffix in ("/chat/completions", "/api/chat"):
        extra += CHAT_OVERHEAD
        messages = body.get("messages")
        for message in messages if isinstance(messages, list) else []:
            if not isinstance(message, dict):
                continue
            extra += PER_MESSAGE_OVERHEAD
            extra += _content_chunks(message.get("content"), chunks)
            extra += _ollama_images(message)
            _message_reasoning(message, chunks)
            if isinstance(message.get("refusal"), str):
                chunks.append(message["refusal"])
            for extra_field in ("tool_calls", "function_call", "name"):
                if message.get(extra_field) is not None:
                    chunks.append(json.dumps(message[extra_field], ensure_ascii=False))
        for definitions in ("tools", "functions", "response_format", "format"):
            if body.get(definitions) is not None:
                chunks.append(json.dumps(body[definitions], ensure_ascii=False))
    elif suffix == "/messages":
        extra += CHAT_OVERHEAD
        extra += _content_chunks(body.get("system"), chunks)
        messages = body.get("messages")
        for message in messages if isinstance(messages, list) else []:
            if not isinstance(message, dict):
                continue
            extra += PER_MESSAGE_OVERHEAD
            content = message.get("content")
            for block in content if isinstance(content, list) else []:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    chunks.append(json.dumps(block.get("input", {}), ensure_ascii=False))
                elif isinstance(block, dict) and block.get("type") == "tool_result":
                    extra += _content_chunks(block.get("content"), chunks)
            extra += _content_chunks(
                [b for b in content if not _is_tool_block(b)]
                if isinstance(content, list)
                else content,
                chunks,
            )
        if body.get("tools") is not None:
            chunks.append(json.dumps(body["tools"], ensure_ascii=False))
    elif suffix == "/completions":
        extra += _token_ids_or_text(body.get("prompt"), chunks)
    elif suffix in ("/embeddings", "/api/embed"):
        extra += _token_ids_or_text(body.get("input"), chunks)
    elif suffix == "/api/generate":
        extra += CHAT_OVERHEAD
        for name in ("system", "prompt", "suffix"):
            extra += _content_chunks(body.get(name), chunks)
        extra += _ollama_images(body)
    elif suffix == "/api/embeddings":
        extra += _token_ids_or_text(body.get("prompt"), chunks)
    elif suffix == "/responses":
        extra += CHAT_OVERHEAD
        extra += _content_chunks(body.get("instructions"), chunks)
        items = body.get("input")
        if isinstance(items, str):
            chunks.append(items)
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            extra += PER_MESSAGE_OVERHEAD
            content = item.get("content")
            extra += _content_chunks(content, chunks)
            kind = item.get("type")
            if kind == "reasoning" and not _reasoning_chunks(content, []):
                _reasoning_chunks(item.get("summary"), chunks)
            elif kind != "reasoning":
                _message_reasoning(item, chunks)
            arguments = item.get("arguments")
            if isinstance(arguments, str):
                chunks.append(arguments)
            elif arguments is not None:
                chunks.append(json.dumps(arguments, ensure_ascii=False))
            if item.get("output") is not None:  # function, custom, shell and computer results
                extra += _tool_output(item["output"], chunks)
            if kind == "custom_tool_call" and isinstance(item.get("input"), str):
                chunks.append(item["input"])
            if kind in ("function_call", "custom_tool_call") and isinstance(item.get("name"), str):
                chunks.append(item["name"])
        if body.get("tools") is not None:
            chunks.append(json.dumps(body["tools"], ensure_ascii=False))
        text = body.get("text")
        if isinstance(text, dict) and text.get("format") is not None:
            chunks.append(json.dumps(text["format"], ensure_ascii=False))
    elif suffix == "/images/generations":
        extra += _content_chunks(body.get("prompt"), chunks)
    elif suffix == "/rerank":
        extra += _content_chunks(body.get("query"), chunks)
        documents = body.get("documents")
        for document in documents if isinstance(documents, list) else []:
            if isinstance(document, dict):  # {"text": ...} documents
                document = document.get("text")
            extra += _content_chunks(document, chunks)
    return chunks, extra


NO_OUTPUT_SUFFIXES = (
    "/embeddings",
    "/api/embed",
    "/api/embeddings",
    "/rerank",
    "/audio/transcriptions",
    "/audio/speech",
    "/images/generations",
)

#: embedding replies have no completion tokens, but capture still shows a vector summary
EMBEDDING_SUFFIXES = ("/embeddings", "/api/embed", "/api/embeddings")


def output_budget(suffix: str, body: dict[str, Any], default_output: int) -> int:
    if suffix in NO_OUTPUT_SUFFIXES:
        return 0
    if suffix in ("/api/chat", "/api/generate"):
        options = body.get("options")
        value = options.get("num_predict") if isinstance(options, dict) else None
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
        return default_output
    for name in ("max_output_tokens", "max_completion_tokens", "max_tokens"):
        value = body.get(name)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return default_output


async def count_prompt(tokenizers: Tokenizers, spec: str, prompt: Prompt) -> int:
    chunks, extra = prompt
    tokenizer = tokenizers.get(spec)

    def count() -> int:
        return extra + sum(tokenizer.count(chunk) for chunk in chunks)

    if tokenizer.blocking:
        return await asyncio.to_thread(count)  # a huge prompt must not stall the event loop
    return count()


async def assess(
    tokenizers: Tokenizers,
    candidates: list[tuple[str, int | None, int | None, str]],
    *,
    suffix: str,
    body: dict[str, Any],
    margin: float,
    default_output: int,
) -> Assessment:
    """``candidates`` are ``(upstream, total window, reported max_input, tokenizer)``.

    Fit is prompt-need vs input room: ``max_input`` when the server said, else ``total - output``.
    Each distinct tokenizer counts the prompt at most once. Members with no known window are
    never filtered, so no counting is done for them.
    """
    from .contexts import input_room

    assessment = Assessment(output=output_budget(suffix, body, default_output))
    rooms = {
        upstream: input_room(total, max_input, assessment.output)
        for upstream, total, max_input, _ in candidates
    }
    if not any(room is not None for room in rooms.values()):
        return assessment

    prompt = extract_prompt(suffix, body)
    counted: dict[str, int] = {}
    for upstream, _total, _max_input, spec in candidates:
        room = rooms[upstream]
        if room is None:
            continue
        if spec not in counted:
            counted[spec] = await count_prompt(tokenizers, spec, prompt)
        need = int(counted[spec] * (1 + margin))  # output already reserved in the room
        assessment.needs[upstream] = need
        if need > room:
            assessment.too_small[upstream] = (room, need)
    if counted:
        assessment.prompt = max(counted.values())
    return assessment
