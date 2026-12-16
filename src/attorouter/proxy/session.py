"""Working out which session a request belongs to (for affinity and prompt-cache keys)."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

from ..config.schema import SessionAffinity


def _text_of(content: Any) -> str:
    """Plain text of a message ``content`` (a string, or OpenAI/Anthropic content blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts)
    return ""


def conversation_fingerprint(group: str, body: dict[str, Any]) -> str | None:
    """Hash of (model group, system prompt, first user message). Every turn of a conversation
    has the same value, so it works for clients that send no session id at all."""
    system_parts = [_text_of(body.get("system"))]
    first_user = ""
    messages = body.get("messages")
    for message in messages if isinstance(messages, list) else []:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role in ("system", "developer"):
            system_parts.append(_text_of(message.get("content")))
        elif role == "user" and not first_user:
            first_user = _text_of(message.get("content"))
    if not first_user:
        return None
    material = "\x00".join([group, "\n".join(p for p in system_parts if p), first_user])
    return hashlib.sha256(material.encode()).hexdigest()


def _body_path(body: dict[str, Any], path: str) -> Any:
    value: Any = body
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def session_id(
    spec: SessionAffinity,
    *,
    headers: Mapping[str, str],
    body: dict[str, Any],
    group: str,
    owner: str,
) -> str | None:
    """The first of ``spec.keys`` that yields a value, scoped and hashed (the raw id never
    leaves this function). None means the request has no session identity."""
    raw: str | None = None
    for key in spec.keys:
        if key.startswith("header:"):
            value = headers.get(key[7:])
            raw = f"h:{value}" if value else None
        elif key.startswith("body:"):
            value = _body_path(body, key[5:])
            raw = f"b:{value}" if isinstance(value, str | int) and value != "" else None
        elif key == "conversation":
            fingerprint = conversation_fingerprint(group, body)
            raw = f"c:{fingerprint}" if fingerprint else None
        if raw:
            break
    if raw is None:
        return None
    scope = owner if spec.scope == "per_key" else "*"
    return hashlib.sha256(f"{scope}\x00{raw}".encode()).hexdigest()[:32]
