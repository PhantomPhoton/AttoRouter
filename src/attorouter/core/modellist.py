"""The model names an upstream says it serves, for the admin UI's model pickers.

Asked on demand (when a model group form needs a dropdown), never on a timer, and never part
of routing: a server that lists nothing or can't be reached just means the form falls back to a
text box.
"""

from __future__ import annotations

from typing import Any

import httpx

from ..config.schema import Upstream

LIST_TIMEOUT = 10.0


class ListError(Exception):
    """Why the models couldn't be listed (shown to the person editing)."""


def models_request(upstream: Upstream) -> tuple[str, dict[str, str]]:
    """Where to ask, and with which headers."""
    base = (upstream.base_url or "").rstrip("/")
    headers: dict[str, str] = {}
    if upstream.type == "anthropic":
        headers["x-api-key"] = upstream.api_key or ""
        headers["anthropic-version"] = upstream.anthropic_version
        url = f"{base}/v1/models?limit=1000"
    else:
        if upstream.api_key:
            headers["authorization"] = f"Bearer {upstream.api_key}"
        url = f"{base}/api/tags" if upstream.type == "ollama" else f"{base}/models"
    headers.update(upstream.headers)
    return url, headers


def _names_of(item: Any) -> list[str]:
    """The names one entry can be asked for. A server that lists the same model once per
    quantisation (Unsloth Studio: ``"id": "org/model", "quant": "UD-Q8_K_XL"``) is asked for
    ``org/model:UD-Q8_K_XL``; the bare id stays too, since that is what it serves by default."""
    if isinstance(item, str):
        return [item]
    if not isinstance(item, dict):
        return []
    name = item.get("id") or item.get("name") or item.get("model")
    if not isinstance(name, str) or not name:
        return []
    quant = item.get("quant")
    if isinstance(quant, str) and quant and not name.endswith(f":{quant}"):
        return [name, f"{name}:{quant}"]
    return [name]


def parse_models(payload: Any) -> list[str]:
    """Names from an OpenAI/Anthropic ``{"data": [{"id": ...}]}`` or Ollama
    ``{"models": [{"name": ...}]}`` reply (tags such as ``llama3:8b`` are part of the name)."""
    if not isinstance(payload, dict):
        return []
    items = payload.get("data")
    if not isinstance(items, list):
        items = payload.get("models")
    names: list[str] = []
    for item in items if isinstance(items, list) else []:
        for name in _names_of(item):
            if name not in names:
                names.append(name)
    return sorted(names)


async def list_models(client: httpx.AsyncClient, upstream: Upstream) -> list[str]:
    """What ``upstream`` serves, limited to its ``models`` allow-list when it has one."""
    url, headers = models_request(upstream)
    try:
        response = await client.get(
            url,
            headers=headers,
            timeout=httpx.Timeout(LIST_TIMEOUT, connect=upstream.timeout.connect),
        )
        response.raise_for_status()
        names = parse_models(response.json())
    except httpx.HTTPStatusError as exc:
        raise ListError(f"{upstream.name} answered {exc.response.status_code}") from exc
    except httpx.HTTPError as exc:
        raise ListError(f"could not reach {upstream.name} ({type(exc).__name__})") from exc
    except ValueError as exc:
        raise ListError(f"{upstream.name} did not return a model list") from exc
    if upstream.models is not None:
        allowed = set(upstream.models)
        names = [n for n in names if n in allowed]
    return names
