"""The config schema (one file per top-level section; see ``CONFIG_FILES``).

Everything is strict: unknown fields are errors. Cross-references (router names,
upstream names, model groups) are checked once the whole document is parsed.
"""

from __future__ import annotations

import ipaddress
import re
from collections import Counter
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .types import DEFAULT_MAX_REQUEST_SIZE, ByteSize, Duration, Identifier, ModelName, Percent

Kind = Literal["chat", "embedding", "rerank", "transcription", "speech", "image"]
Capability = Literal["tools", "vision", "thinking", "audio"]
Select = Literal["first", "random", "round_robin", "least_busy"]
FallThrough = Literal["unavailable", "busy"]

MAX_STATS_BUCKETS = 20_000


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------- server


class ServerConfig(_Strict):
    host: str = "127.0.0.1"
    port: int = Field(4000, ge=1, le=65535)
    state_dir: Path | None = None


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


#: one file per top-level section, in the config directory: ``<name>.yaml``
CONFIG_FILES = (
    "server",
    "admin",
    "stats",
    "adapters",
    "response_pins",
    "upstreams",
    "routers",
    "models",
    "keys",
)
ConfigFile = Literal[
    "server",
    "admin",
    "stats",
    "adapters",
    "response_pins",
    "upstreams",
    "routers",
    "models",
    "keys",
]


class AdminConfig(_Strict):
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = Field(4001, ge=1, le=65535)
    socket: str | None = None
    allow_remote: bool = False
    #: Host header names the admin listener answers to ("*" = any, the default); loopback
    #: names are always accepted. List names to turn the DNS-rebinding filter on.
    allowed_hosts: list[str] = Field(default_factory=lambda: ["*"])
    #: false, true (every file but admin.yaml), or the names of the files the UI may write
    allow_config_edit: bool | list[ConfigFile] = False
    config_backups: int = Field(10, ge=0)  # <file>.yaml.bak.<ts> files kept by editor saves
    metrics: bool = False  # serve Prometheus /metrics on the admin listener
    #: what keys generated from the UI start with (letters, digits, '-', '_' or '.')
    key_prefix: Annotated[str, Field(max_length=32, pattern=r"^[A-Za-z0-9_.-]*$")] = (
        "sk-attorouter-"
    )

    def editable_files(self) -> frozenset[str]:
        """The config files (``upstreams``, ``keys``, ...) the admin API may write. ``true``
        means all of them except ``admin``, which holds this very switch: it has to be named."""
        if self.allow_config_edit is True:
            return frozenset(CONFIG_FILES) - {"admin"}
        if self.allow_config_edit is False:
            return frozenset()
        return frozenset(self.allow_config_edit)

    @model_validator(mode="after")
    def _check_binding(self) -> AdminConfig:
        exposed = self.enabled and self.socket is None and not is_loopback(self.host)
        if exposed and not self.allow_remote:
            raise ValueError(
                f"admin.host {self.host!r} is not a loopback address; the admin listener "
                "has no authentication, so set admin.allow_remote: true (and put an "
                "authenticating reverse proxy in front), use admin.socket, or bind 127.0.0.1"
            )
        return self


class StatsTier(_Strict):
    bucket: Duration
    retention: Duration

    @model_validator(mode="after")
    def _check(self) -> StatsTier:
        if self.bucket <= 0:
            raise ValueError("stats tier bucket must be greater than zero")
        if self.retention < self.bucket:
            raise ValueError("stats tier retention must be at least one bucket")
        return self


def _default_stats_tiers() -> list[StatsTier]:
    return [
        StatsTier.model_construct(bucket=3600.0, retention=30 * 86400.0),
        StatsTier.model_construct(bucket=86400.0, retention=365 * 86400.0),
    ]


class StatsConfig(_Strict):
    enabled: bool = True
    file: Path = Path("stats.json")
    flush_interval: Duration = 300.0
    # Resolutions, finest first. Each finished request is counted in every tier.
    tiers: list[StatsTier] = Field(default_factory=_default_stats_tiers, min_length=1)

    @model_validator(mode="after")
    def _check_ranges(self) -> StatsConfig:
        if self.flush_interval <= 0:
            raise ValueError("stats.flush_interval must be greater than zero")
        for finer, coarser in zip(self.tiers, self.tiers[1:], strict=False):
            if coarser.bucket <= finer.bucket:
                raise ValueError("stats.tiers must be ordered finest bucket first, without repeats")
            if coarser.retention <= finer.retention:
                raise ValueError(
                    "each stats tier must keep data longer than the finer tier before it"
                )
        buckets = sum(tier.retention / tier.bucket for tier in self.tiers)
        if buckets > MAX_STATS_BUCKETS:
            raise ValueError(
                f"stats.tiers add up to {buckets:.0f} buckets; the maximum is {MAX_STATS_BUCKETS}"
            )
        return self


class AdaptersConfig(_Strict):
    strict: bool = True


# ------------------------------------------------------------------ upstreams


class ResponsePinsConfig(_Strict):
    """Pinning of OpenAI Responses ids to the upstream that created them."""

    ttl: Duration = 30 * 86400.0  # how long an id stays pinned (OpenAI keeps responses 30 days)
    max_entries: int = Field(100_000, ge=1)
    file: Path = Path("response_pins.json")  # under server.state_dir; no state_dir = memory only
    unknown_id: Literal["reject", "route"] = "reject"


class Timeouts(_Strict):
    connect: Duration = 5.0
    first_byte: Duration = 120.0
    total: Duration = 600.0
    idle: Duration = 60.0


class Health(_Strict):
    interval: Duration = 10.0
    probe: Literal["auto", "models", "none"] = "auto"
    failure_threshold: int = Field(3, ge=1)
    recovery_threshold: int = Field(2, ge=1)


_ANTHROPIC_ONLY = ("anthropic_version", "anthropic_beta", "default_max_tokens")


def _validate_tokenizer(value: str) -> str:
    if value == "estimate" or (value.startswith("hf:") and len(value) > 3):
        return value
    raise ValueError("must be 'estimate' or 'hf:<path to tokenizer.json>'")


class Upstream(_Strict):
    name: Identifier
    type: Literal["openai", "ollama", "anthropic"]
    base_url: str | None = None
    api_key: str | None = None
    max_concurrent: int = Field(ge=1)
    headers: dict[str, str] = Field(default_factory=dict)
    timeout: Timeouts = Field(default_factory=Timeouts)
    health: Health = Field(default_factory=Health)
    models: list[ModelName] | None = None
    stream_usage: bool = True
    # A number of tokens, or "auto" to read it from the server (type: openai, llama.cpp /props).
    context: Annotated[int, Field(gt=0)] | Literal["auto"] | None = None
    context_poll: Duration = 15.0  # with context: auto, how often to re-read the window
    tokenizer: str = "estimate"
    paused: bool = False
    cache_style: Literal["auto", "anthropic", "openai", "none"] = "auto"
    anthropic_version: str = "2023-06-01"
    anthropic_beta: list[str] = Field(default_factory=list)
    default_max_tokens: int = Field(4096, gt=0)
    slot_pinning: bool = False  # llama.cpp: send id_slot so a session keeps its KV-cache slot
    loaded_poll: Duration = 5.0  # type: ollama: how often to ask which models are loaded (0 = never)

    @field_validator("tokenizer")
    @classmethod
    def _check_tokenizer(cls, value: str) -> str:
        return _validate_tokenizer(value)

    @model_validator(mode="after")
    def _check_upstream(self) -> Upstream:
        if self.base_url is None:
            if self.type != "anthropic":
                raise ValueError("base_url is required")
            self.base_url = "https://api.anthropic.com"
        if not re.match(r"^https?://", self.base_url):
            raise ValueError("base_url must start with http:// or https://")
        self.base_url = self.base_url.rstrip("/")
        if self.type != "anthropic":
            stray = [f for f in _ANTHROPIC_ONLY if f in self.model_fields_set]
            if stray:
                raise ValueError(f"{', '.join(stray)} only apply to type: anthropic")
        if self.slot_pinning and self.type != "openai":
            raise ValueError("slot_pinning only applies to type: openai (a llama.cpp server)")
        if self.type != "ollama" and "loaded_poll" in self.model_fields_set:
            raise ValueError("loaded_poll only applies to type: ollama")
        if self.context == "auto" and self.type != "openai":
            raise ValueError("context: auto only applies to type: openai (a llama.cpp server)")
        if "context_poll" in self.model_fields_set and self.context != "auto":
            raise ValueError("context_poll only applies with context: auto")
        if self.context_poll <= 0:
            raise ValueError("context_poll must be greater than zero")
        return self


# ---------------------------------------------------------------- model groups


class Member(_Strict):
    upstream: Identifier
    model: ModelName | None = None
    context: int | None = Field(None, gt=0)
    tokenizer: str | None = None
    #: what the model can do, if the config knows better than the upstream says; a member
    #: that sets none takes its group's (unset everywhere: read from the upstream)
    capabilities: list[Capability] | None = None

    @field_validator("capabilities", mode="before")
    @classmethod
    def _capability_list(cls, value: Any) -> Any:
        return [value] if isinstance(value, str) else value

    @model_validator(mode="before")
    @classmethod
    def _shorthand(cls, data: Any) -> Any:
        """Accept ``"upstream"`` and ``"upstream/model"`` as shorthand."""
        if isinstance(data, str):
            upstream, sep, model = data.partition("/")
            return {"upstream": upstream, "model": model} if sep else {"upstream": upstream}
        return data

    @field_validator("tokenizer")
    @classmethod
    def _check_tokenizer(cls, value: str | None) -> str | None:
        return None if value is None else _validate_tokenizer(value)


class ModelGroup(_Strict):
    name: ModelName
    router: Identifier
    members: list[Member] = Field(min_length=1)
    kind: list[Kind] | None = None
    capabilities: list[Capability] | None = None  # the default for members that set none

    @field_validator("kind", "capabilities", mode="before")
    @classmethod
    def _kind_list(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [value]
        return value

    @model_validator(mode="after")
    def _default_member_models(self) -> ModelGroup:
        for member in self.members:
            if member.model is None:
                member.model = self.name
            if member.capabilities is None:
                member.capabilities = self.capabilities
        return self


# -------------------------------------------------------------------- routers


class Tier(_Strict):
    upstreams: list[Identifier] = Field(min_length=1)
    select: Select = "first"
    fall_through: list[FallThrough] = Field(default_factory=lambda: ["unavailable"])
    busy_wait: Duration = 0.0

    @model_validator(mode="after")
    def _check_fall_through(self) -> Tier:
        if "unavailable" not in self.fall_through:
            self.fall_through.insert(0, "unavailable")  # always in effect
        if self.busy_wait > 0 and "busy" not in self.fall_through:
            raise ValueError("busy_wait only applies when fall_through includes 'busy'")
        return self


class QueueConfig(_Strict):
    #: 0 = wait until the client leaves or a member can take the request
    max_wait: Duration = 0.0
    max_depth: int = Field(200, ge=1)


class RetryConfig(_Strict):
    attempts: int = Field(2, ge=0)


_AFFINITY_KEY = re.compile(r"^(conversation|header:[A-Za-z0-9-]+|body:[A-Za-z0-9_.]+)$")


class SessionAffinity(_Strict):
    enabled: bool = False
    keys: list[str] = Field(
        default_factory=lambda: ["header:X-Session-Id", "body:user", "conversation"]
    )
    scope: Literal["per_key", "global"] = "per_key"
    ttl: Duration = 1800.0
    busy_wait: Duration = 10.0
    repin: bool = True

    @field_validator("keys")
    @classmethod
    def _check_keys(cls, value: list[str]) -> list[str]:
        for key in value:
            if not _AFFINITY_KEY.match(key):
                raise ValueError(
                    f"invalid session key {key!r}; use header:<Name>, body:<field> or conversation"
                )
        return value


class AnthropicCache(_Strict):
    auto_cache_control: bool = True
    ttl: Literal["5m", "1h"] = "5m"


class OpenAICache(_Strict):
    system_first: bool = False
    cache_key: Literal["none", "session", "router"] = "none"
    retention: Literal["default", "24h"] = "default"


class PromptCache(_Strict):
    enabled: bool = False
    anthropic: AnthropicCache = Field(default_factory=AnthropicCache)
    openai: OpenAICache = Field(default_factory=OpenAICache)


class ContextCheck(_Strict):
    enabled: bool = True
    margin: Percent = 0.10
    default_output: int = Field(1024, ge=0)


class Router(_Strict):
    tiers: list[Tier] = Field(min_length=1)
    queue: QueueConfig = Field(default_factory=QueueConfig)
    retry: RetryConfig = Field(default_factory=RetryConfig)
    session_affinity: SessionAffinity = Field(default_factory=SessionAffinity)
    prompt_cache: PromptCache = Field(default_factory=PromptCache)
    context_check: ContextCheck = Field(default_factory=ContextCheck)
    #: largest request body this router accepts; transcription uploads are held whole up to it
    max_request_size: ByteSize = DEFAULT_MAX_REQUEST_SIZE

    @property
    def buffer_budget(self) -> int:
        """Bytes of request bodies this router may hold at once: queue depth x max request size."""
        return self.queue.max_depth * self.max_request_size


# ----------------------------------------------------------------------- keys


class RateLimit(_Strict):
    """Per-key limits; leave one out for no limit of that kind."""

    requests_per_minute: int | None = Field(None, ge=1)
    tokens_per_minute: int | None = Field(None, ge=1)
    tokens_per_day: int | None = Field(None, ge=1)


class AccessKey(_Strict):
    name: str = Field(min_length=1)
    #: the secret: plaintext, ``sha256:<hex>``, or empty (``""``) for an *open* key, which
    #: accepts requests that present no key or one that matches no other key
    key: str
    priority: int = 10
    models: list[ModelName] | None = None
    max_concurrent: int | None = Field(None, ge=1)
    rate_limit: RateLimit | None = None
    capture_bodies: bool = False
    enabled: bool = True

    @property
    def is_open(self) -> bool:
        return self.key == ""

    @field_validator("key")
    @classmethod
    def _check_key(cls, value: str) -> str:
        if value.startswith("sha256:") and not re.fullmatch(r"sha256:[0-9a-f]{64}", value):
            raise ValueError("a sha256: key must be followed by 64 lowercase hex characters")
        return value


# ------------------------------------------------------------------- top level


class Config(_Strict):
    server: ServerConfig = Field(default_factory=ServerConfig)
    admin: AdminConfig = Field(default_factory=AdminConfig)
    stats: StatsConfig = Field(default_factory=StatsConfig)
    adapters: AdaptersConfig = Field(default_factory=AdaptersConfig)
    response_pins: ResponsePinsConfig = Field(default_factory=ResponsePinsConfig)
    upstreams: list[Upstream] = Field(default_factory=list)  # none yet: add them in the UI
    routers: dict[Identifier, Router] = Field(default_factory=dict)
    models: list[ModelGroup] = Field(default_factory=list)
    keys: list[AccessKey] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_references(self) -> Config:
        problems: list[str] = []

        def duplicates(names: list[str]) -> list[str]:
            return sorted(n for n, count in Counter(names).items() if count > 1)

        for dup in duplicates([u.name for u in self.upstreams]):
            problems.append(f"upstreams: duplicate upstream name {dup!r}")
        for dup in duplicates([g.name for g in self.models]):
            problems.append(f"models: duplicate model group name {dup!r}")
        for dup in duplicates([k.name for k in self.keys]):
            problems.append(f"keys: duplicate key name {dup!r}")
        if sum(1 for k in self.keys if k.is_open) > 1:
            problems.append("keys: only one key may be open (have an empty `key`)")
        if duplicates([k.key for k in self.keys if not k.is_open]):
            problems.append("keys: two keys share the same secret")

        upstreams = {u.name: u for u in self.upstreams}
        groups = {g.name: g for g in self.models}

        for router_name, router in self.routers.items():
            seen_in_router: set[str] = set()
            for t, tier in enumerate(router.tiers):
                for up in tier.upstreams:
                    if up not in upstreams:
                        problems.append(
                            f"routers.{router_name}.tiers[{t}]: unknown upstream {up!r}"
                        )
                    elif up in seen_in_router:
                        problems.append(
                            f"routers.{router_name}: upstream {up!r} appears in more than one tier"
                        )
                    seen_in_router.add(up)

        for g, group in enumerate(self.models):
            where = f"models[{g}] ({group.name})"
            if group.router not in self.routers:
                problems.append(f"{where}: unknown router {group.router!r}")
            seen_members: set[str] = set()
            for member in group.members:
                upstream = upstreams.get(member.upstream)
                if upstream is None:
                    problems.append(f"{where}: unknown upstream {member.upstream!r}")
                    continue
                if member.upstream in seen_members:
                    problems.append(
                        f"{where}: more than one member on upstream {member.upstream!r}"
                    )
                seen_members.add(member.upstream)
                if upstream.models is not None and member.model not in upstream.models:
                    problems.append(
                        f"{where}: upstream {upstream.name!r} does not list model "
                        f"{member.model!r} in its models allow-list"
                    )
                # Members inherit context and tokenizer from their upstream.
                if member.context is None and isinstance(upstream.context, int):
                    member.context = upstream.context
                if member.tokenizer is None:
                    member.tokenizer = upstream.tokenizer

        for k, key in enumerate(self.keys):
            for model in key.models or []:
                if model not in groups:
                    problems.append(f"keys[{k}] ({key.name}): unknown model group {model!r}")

        if problems:
            raise ValueError("\n".join(problems))
        return self
