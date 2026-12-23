"""What the Manage page's forms show for an upstream, a router, a model group and a key.

The browser renders these specs; ``tests/test_forms.py`` checks that every field of the
config schema appears in them, so a setting added to the schema can't be left out of the UI.

A field is ``{"key", "label", "type", ...}``. Types:

``text``, ``int``, ``duration`` (``10s``), ``percent`` (``10%``), ``bool``, ``select``
(``options``), ``multi`` (several of ``options``), ``list`` (comma separated), ``map``
(``Name: value`` lines), ``context`` (a number or ``auto``), ``ref`` / ``refs`` (one / several
upstreams or routers, by ``of``), ``object`` (a nested group of ``fields``) and ``repeat`` (a
list of such groups the user can add to and remove from).

``model`` is a model name on the upstream chosen in the sibling field named by ``follows``: a
dropdown of what that upstream reports, with a way to type one it doesn't list.

``editfiles`` is the one-off ``admin.allow_config_edit`` control: no, yes (all but admin.yaml),
or a chosen list of ``options``.

``default`` is what the schema uses when the key is absent (shown as a placeholder, and why an
untouched field writes nothing to the file). ``when`` shows a field only while a sibling has one
of the listed values.
"""

from __future__ import annotations

from typing import Any

Field = dict[str, Any]


def _f(key: str, label: str, type_: str = "text", **extra: Any) -> Field:
    return {"key": key, "label": label, "type": type_, **extra}


UPSTREAM: list[Field] = [
    _f(
        "type",
        "Type",
        "select",
        options=["openai", "ollama", "anthropic"],
        required=True,
        help="openai: llama.cpp, vLLM, OpenAI and anything that speaks its API. ollama. anthropic.",
    ),
    _f(
        "base_url",
        "Base URL",
        required=True,
        placeholder="http://host:8080/v1",
        help="openai: include /v1. ollama: no path. anthropic: optional.",
    ),
    _f("api_key", "API key", help="A literal key or ${ENV_VAR} / ${file:/path}. Optional."),
    _f(
        "max_concurrent",
        "Slots",
        "int",
        required=True,
        min=1,
        help="Requests this upstream may serve at once (llama.cpp: its --parallel).",
    ),
    _f(
        "models",
        "Allowed models",
        "list",
        help="Comma separated. Only these upstream model names may be routed here; empty = any.",
    ),
    _f(
        "context",
        "Context window",
        "context",
        help="Tokens the server actually runs with, or 'auto' (type openai, llama.cpp) to read it.",
    ),
    _f(
        "context_poll",
        "Re-read window every",
        "duration",
        default="15s",
        when={"context": ["auto"]},
    ),
    _f("tokenizer", "Tokenizer", default="estimate", help="'estimate' or hf:<path/tokenizer.json>"),
    _f("paused", "Paused", "bool", default=False, help="Take no new work (maintenance)."),
    _f(
        "stream_usage",
        "Ask for usage in streams",
        "bool",
        default=True,
        advanced=True,
        help="Sends stream_options.include_usage. Turn off for servers that reject it.",
    ),
    _f(
        "cache_style",
        "Prompt cache style",
        "select",
        options=["auto", "anthropic", "openai", "none"],
        default="auto",
        advanced=True,
    ),
    _f(
        "headers",
        "Extra headers",
        "map",
        advanced=True,
        help="One 'Name: value' per line, sent on every request.",
    ),
    _f(
        "timeout",
        "Timeouts",
        "object",
        advanced=True,
        fields=[
            _f("connect", "Connect", "duration", default="5s"),
            _f("first_byte", "First byte", "duration", default="120s"),
            _f("total", "Total", "duration", default="600s"),
            _f("idle", "Idle between chunks", "duration", default="60s"),
        ],
    ),
    _f(
        "health",
        "Health checks",
        "object",
        advanced=True,
        fields=[
            _f("interval", "Probe every", "duration", default="10s"),
            _f(
                "probe",
                "Probe",
                "select",
                options=["auto", "models", "none"],
                default="auto",
                help="none: judge by real requests only.",
            ),
            _f("failure_threshold", "Failures to mark down", "int", default=3, min=1),
            _f("recovery_threshold", "Successes to mark up", "int", default=2, min=1),
        ],
    ),
    _f(
        "slot_pinning",
        "Pin sessions to slots",
        "bool",
        default=False,
        advanced=True,
        when={"type": ["openai"]},
        help="llama.cpp: send id_slot so a session keeps its KV-cache slot.",
    ),
    _f(
        "loaded_poll",
        "Ask what is loaded every",
        "duration",
        default="5s",
        advanced=True,
        when={"type": ["ollama"]},
        help="0 = never.",
    ),
    _f(
        "anthropic_version",
        "anthropic-version",
        default="2023-06-01",
        advanced=True,
        when={"type": ["anthropic"]},
    ),
    _f(
        "anthropic_beta",
        "anthropic-beta",
        "list",
        advanced=True,
        when={"type": ["anthropic"]},
        help="Comma separated.",
    ),
    _f(
        "default_max_tokens",
        "Default max_tokens",
        "int",
        default=4096,
        min=1,
        advanced=True,
        when={"type": ["anthropic"]},
    ),
]

CAPABILITY_OPTIONS = ["tools", "vision", "thinking", "audio"]

MODEL_GROUP: list[Field] = [
    _f(
        "router",
        "Router",
        "ref",
        of="routers",
        required=True,
        help="Decides which member serves a request.",
    ),
    _f(
        "members",
        "Members",
        "repeat",
        required=True,
        add="Add member",
        fields=[
            _f("upstream", "Upstream", "ref", of="upstreams", required=True),
            _f(
                "model",
                "Model on it",
                "model",
                follows="upstream",
                help="The name that upstream knows it by. Blank = the group's own name.",
            ),
            _f("context", "Context window", "int", min=1, help="Overrides the upstream's."),
            _f("tokenizer", "Tokenizer", help="'estimate' or hf:<path>; overrides the upstream's."),
            _f(
                "capabilities",
                "Capabilities",
                "multi",
                options=CAPABILITY_OPTIONS,
                help="What this model can do, if you know better than the upstream reports. "
                "Ticking none = read them from the upstream. Overrides the group's.",
            ),
        ],
    ),
    _f(
        "capabilities",
        "Capabilities",
        "multi",
        options=CAPABILITY_OPTIONS,
        help="For members that don't say. Requests that need tools or images only go to members "
        "that can take them; what at least one member can do is what the model reports to clients.",
    ),
    _f(
        "kind",
        "Kinds",
        "multi",
        options=["chat", "embedding", "rerank", "transcription", "speech", "image"],
        help="What the group serves. Leave empty to infer it.",
    ),
]

ROUTER: list[Field] = [
    _f(
        "tiers",
        "Tiers",
        "repeat",
        required=True,
        add="Add tier",
        help="Tried in order. Later tiers take work when earlier ones are down (or busy).",
        fields=[
            _f("upstreams", "Upstreams", "refs", of="upstreams", required=True),
            _f(
                "select",
                "Pick",
                "select",
                options=["first", "random", "round_robin", "least_busy"],
                default="first",
            ),
            _f(
                "fall_through",
                "Fall through to the next tier when",
                "multi",
                options=["unavailable", "busy"],
                default=["unavailable"],
                help="'unavailable' always applies.",
            ),
            _f(
                "busy_wait",
                "Wait for a free slot first",
                "duration",
                default="0s",
                help="Only with 'busy'.",
            ),
        ],
    ),
    _f(
        "queue",
        "Queue",
        "object",
        help="how long, and how many, requests may wait for a free slot",
        fields=[
            _f(
                "max_wait",
                "Longest wait",
                "duration",
                default="0s",
                help="0 = wait until the client leaves or a member can take it.",
            ),
            _f("max_depth", "Most waiting", "int", default=200, min=1),
        ],
    ),
    _f(
        "max_request_size",
        "Largest request",
        "text",
        default="64MB",
        help="Largest request body. The router holds at most queue depth x this in memory.",
    ),
    _f(
        "retry",
        "Retry",
        "object",
        help="other upstreams to try when one fails before its first byte",
        fields=[_f("attempts", "Extra attempts", "int", default=2, min=0)],
    ),
    _f(
        "session_affinity",
        "Session affinity",
        "object",
        help="keep one conversation on the same upstream",
        fields=[
            _f("enabled", "Enabled", "bool", default=False),
            _f(
                "keys",
                "Session identity, in order",
                "list",
                default=["header:X-Session-Id", "body:user", "conversation"],
                help="Comma separated: header:<Name>, body:<field>, conversation.",
            ),
            _f("scope", "Scope", "select", options=["per_key", "global"], default="per_key"),
            _f("ttl", "Remember a session for", "duration", default="30m"),
            _f("busy_wait", "Wait for the pinned member", "duration", default="10s"),
            _f("repin", "Re-pin when it moves", "bool", default=True),
        ],
    ),
    _f(
        "prompt_cache",
        "Prompt cache",
        "object",
        help="shape requests so upstream prompt caches hit",
        fields=[
            _f("enabled", "Enabled", "bool", default=False),
            _f(
                "anthropic",
                "Anthropic upstreams",
                "object",
                fields=[
                    _f("auto_cache_control", "Add cache_control", "bool", default=True),
                    _f("ttl", "Cache lifetime", "select", options=["5m", "1h"], default="5m"),
                ],
            ),
            _f(
                "openai",
                "OpenAI-style upstreams",
                "object",
                fields=[
                    _f("system_first", "Put the system prompt first", "bool", default=False),
                    _f(
                        "cache_key",
                        "prompt_cache_key",
                        "select",
                        options=["none", "session", "router"],
                        default="none",
                    ),
                    _f(
                        "retention",
                        "Retention",
                        "select",
                        options=["default", "24h"],
                        default="default",
                    ),
                ],
            ),
        ],
    ),
    _f(
        "context_check",
        "Context-window check",
        "object",
        help="refuse requests that cannot fit the model's context",
        fields=[
            _f("enabled", "Enabled", "bool", default=True),
            _f("margin", "Safety margin", "percent", default="10%"),
            _f("default_output", "Reserve for the reply (tokens)", "int", default=1024, min=0),
        ],
    ),
]

#: the settings files (``server.yaml``, ...): one block each, edited in place
SERVER: list[Field] = [
    _f(
        "host",
        "Listen address",
        default="127.0.0.1",
        help="Where the client API listens. Use 0.0.0.0 to serve other machines. Needs a restart.",
    ),
    _f("port", "Port", "int", default=4000, min=1, help="Client API port. Needs a restart."),
    _f(
        "state_dir",
        "State directory",
        placeholder="(none: nothing is kept across restarts)",
        help="Where statistics and response pins are kept. Needs a restart.",
    ),
]

ADMIN: list[Field] = [
    _f("enabled", "Admin listener", "bool", default=True, help="Needs a restart."),
    _f(
        "host",
        "Listen address",
        default="127.0.0.1",
        help="The admin listener has no sign-in of its own. A non-loopback address also needs "
        "'Allow remote'. Needs a restart.",
    ),
    _f("port", "Port", "int", default=4001, min=1, help="Needs a restart."),
    _f("socket", "Unix socket", help="Listen on this socket path instead of a TCP address."),
    _f(
        "allow_remote",
        "Allow remote",
        "bool",
        default=False,
        help="Acknowledge a non-loopback address (put an authenticating proxy in front).",
    ),
    _f(
        "allowed_hosts",
        "Allowed Host headers",
        "list",
        default=["*"],
        help="Comma separated. * accepts any host name (the default). List names to accept only "
        "those (plus localhost, 127.0.0.1 and ::1): a guard against DNS rebinding.",
    ),
    _f(
        "allow_config_edit",
        "Editing from this page",
        "editfiles",
        default=False,
        options=[
            "server",
            "admin",
            "stats",
            "adapters",
            "response_pins",
            "upstreams",
            "routers",
            "models",
            "keys",
        ],
        help="Which config files this page may write. 'All' leaves out admin.yaml, which holds "
        "this switch: list it to allow editing it here.",
    ),
    _f("config_backups", "Backups kept per file", "int", default=10, min=0),
    _f("metrics", "Prometheus /metrics", "bool", default=False),
    _f(
        "key_prefix",
        "New key prefix",
        default="sk-attorouter-",
        help="What keys generated here start with: letters, digits, '-', '_' or '.', up to 32.",
    ),
]

STATS: list[Field] = [
    _f("enabled", "Collect statistics", "bool", default=True),
    _f("file", "File", default="stats.json", help="Under the state directory."),
    _f("flush_interval", "Save every", "duration", default="5m"),
    _f(
        "tiers",
        "Resolutions",
        "repeat",
        add="Add resolution",
        default=[
            {"bucket": "1h", "retention": "30d"},
            {"bucket": "1d", "retention": "365d"},
        ],
        help="Finest first; each keeps data longer than the one before it.",
        fields=[
            _f("bucket", "Bucket size", "duration", required=True, placeholder="1h"),
            _f("retention", "Keep for", "duration", required=True, placeholder="30d"),
        ],
    ),
]

ADAPTERS: list[Field] = [
    _f(
        "strict",
        "Strict",
        "bool",
        default=True,
        help="Answer 400 when an API adapter can't translate a feature (thinking blocks, "
        "logprobs, ...). Off: drop what has no equivalent instead.",
    ),
]

RESPONSE_PINS: list[Field] = [
    _f(
        "ttl",
        "Remember a response id for",
        "duration",
        default="30d",
        help="OpenAI Responses ids are pinned to the upstream that created them.",
    ),
    _f("max_entries", "Most ids remembered", "int", default=100000, min=1),
    _f("file", "File", default="response_pins.json", help="Under the state directory."),
    _f(
        "unknown_id",
        "Unknown id",
        "select",
        options=["reject", "route"],
        default="reject",
        help="reject: refuse a request continuing an id we don't know. route: route it anyway.",
    ),
]

# An access key. Its name and secret are not fields: the page asks for the name (and the prefix
# of the secret it generates) when creating one, and rotating is a button of its own.
KEYS: list[Field] = [
    _f("priority", "Priority", "int", default=10, help="Lower wins when requests queue."),
    _f(
        "models",
        "Models",
        "refs",
        of="groups",
        help="The model groups this key may use. None ticked = all of them.",
    ),
    _f(
        "max_concurrent",
        "Max concurrent",
        "int",
        min=1,
        help="Requests this key may have in flight at once. Empty = no limit.",
    ),
    _f(
        "rate_limit",
        "Rate limits",
        "object",
        help="Empty = no limit of that kind.",
        fields=[
            _f("requests_per_minute", "Requests / minute", "int", min=1),
            _f("tokens_per_minute", "Tokens / minute", "int", min=1),
            _f("tokens_per_day", "Tokens / day", "int", min=1),
        ],
    ),
    _f(
        "capture_bodies",
        "Capture bodies",
        "bool",
        default=False,
        help="Stream its prompts and responses to the Monitor page (live only, never stored).",
    ),
    _f("enabled", "Enabled", "bool", default=True),
]

FORMS: dict[str, list[Field]] = {
    "upstreams": UPSTREAM,
    "models": MODEL_GROUP,
    "routers": ROUTER,
    "keys": KEYS,
    "server": SERVER,
    "admin": ADMIN,
    "stats": STATS,
    "adapters": ADAPTERS,
    "response_pins": RESPONSE_PINS,
}
