"""Upstream prompt caching: add the right hint to a request for the member it is going to."""

from __future__ import annotations

import copy
from typing import Any
from urllib.parse import urlparse

from ..config.schema import PromptCache, Upstream

_UNCACHEABLE_BLOCKS = {"thinking", "redacted_thinking"}


def resolve_style(upstream: Upstream, model: str | None) -> str:
    """``anthropic``, ``openai`` or ``none`` for this upstream and member model."""
    if upstream.cache_style != "auto":
        return upstream.cache_style
    if upstream.type == "anthropic":
        return "anthropic"
    if upstream.type == "ollama":
        return "none"
    host = urlparse(upstream.base_url or "").hostname or ""
    lowered = (model or "").lower()
    if host == "api.openai.com" or host.endswith(".openai.azure.com"):
        return "openai"
    if host == "api.anthropic.com" or "claude" in lowered or lowered.startswith("anthropic/"):
        return "anthropic"
    return "none"


def _has_cache_control(value: Any) -> bool:
    if isinstance(value, dict):
        return "cache_control" in value or any(_has_cache_control(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_cache_control(v) for v in value)
    return False


def _mark_last_block(content: Any, marker: dict[str, Any]) -> Any:
    """Put the marker on the last block of ``content``, turning a string into a block list.
    Returns the new content, or None if there is nothing it can safely be attached to."""
    if isinstance(content, str):
        return [{"type": "text", "text": content, "cache_control": marker}] if content else None
    if isinstance(content, list) and content:
        last = content[-1]
        if not isinstance(last, dict) or last.get("type") in _UNCACHEABLE_BLOCKS:
            return None
        if last.get("type") == "text" and not last.get("text"):
            return None
        last["cache_control"] = marker
        return content
    return None


def apply_anthropic(payload: dict[str, Any], cfg: PromptCache, *, native: bool) -> dict[str, Any]:
    """``native`` is a real Anthropic body (top-level ``system``); otherwise an OpenAI-format
    body headed for a gateway in front of Claude (system messages inside ``messages``)."""
    if _has_cache_control(payload):
        return payload  # the client knows what it wants
    marker: dict[str, Any] = {"type": "ephemeral"}
    if cfg.anthropic.ttl == "1h":
        marker["ttl"] = "1h"
    out = copy.deepcopy(payload)
    messages = out.get("messages")
    if not isinstance(messages, list):
        return payload

    if native:
        marked = _mark_last_block(out.get("system"), marker)
        if marked is not None:
            out["system"] = marked
    else:
        system_index = next(
            (
                i
                for i in range(len(messages) - 1, -1, -1)
                if isinstance(messages[i], dict)
                and messages[i].get("role") in ("system", "developer")
            ),
            None,
        )
        if system_index is not None:
            marked = _mark_last_block(messages[system_index].get("content"), marker)
            if marked is not None:
                messages[system_index]["content"] = marked

    if messages and isinstance(messages[-1], dict):
        marked = _mark_last_block(messages[-1].get("content"), marker)
        if marked is not None:
            messages[-1]["content"] = marked
    return out


def apply_openai(
    payload: dict[str, Any], cfg: PromptCache, *, session: str | None, router_key: str
) -> dict[str, Any]:
    out = dict(payload)
    settings = cfg.openai
    messages = out.get("messages")
    if settings.system_first and isinstance(messages, list):
        is_system = lambda m: isinstance(m, dict) and m.get("role") in ("system", "developer")  # noqa: E731
        out["messages"] = [m for m in messages if is_system(m)] + [
            m for m in messages if not is_system(m)
        ]
    if "prompt_cache_key" not in out:
        if settings.cache_key == "session" and session is not None:
            out["prompt_cache_key"] = session
        elif settings.cache_key == "router":
            out["prompt_cache_key"] = router_key
    if settings.retention == "24h" and "prompt_cache_retention" not in out:
        out["prompt_cache_retention"] = "24h"
    return out


def apply(
    payload: dict[str, Any],
    *,
    upstream: Upstream,
    model: str | None,
    cfg: PromptCache,
    session: str | None,
    router_key: str,
) -> tuple[dict[str, Any], str]:
    """Returns the (possibly new) payload and the style that was applied (``none`` if none)."""
    if not cfg.enabled:
        return payload, "none"
    style = resolve_style(upstream, model)
    if style == "anthropic" and cfg.anthropic.auto_cache_control:
        return apply_anthropic(payload, cfg, native=upstream.type == "anthropic"), style
    if style == "openai":
        return apply_openai(payload, cfg, session=session, router_key=router_key), style
    return payload, "none"
