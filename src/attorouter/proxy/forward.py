"""Talk to one upstream and relay its answer back to the client."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, MutableMapping
from dataclasses import dataclass
from typing import Any

import anyio
import httpx
from fastapi.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from ..config.schema import Upstream
from ..core import Runtime, Target
from ..core.context import EMBEDDING_SUFFIXES, NO_OUTPUT_SUFFIXES
from ..core.errors import ProxyError
from ..core.monitor import BodyTap, Trace
from ..core.scheduler import Lease
from ..core.usage import ResponseObserver
from . import ollama, promptcache, streams, translate
from .streams import JsonTranslator, Translator
from .upload import Upload

log = logging.getLogger("attorouter.request")

PASSTHROUGH_RESPONSE_HEADERS = ("content-type", "retry-after")
CHARS_PER_TOKEN = 3
NDJSON_TYPE = "application/x-ndjson"


FAILURE_REASONS = {
    "upstream_timeout": "timeout",
    "upstream_unreachable": "unreachable",
    "upstream_removed": "removed",
}


class UpstreamFailure(ProxyError):
    """The upstream could not be reached or did not answer in time (before any response).

    Safe to retry on another member."""


def upstream_protocol(target: Target) -> str:
    return "anthropic" if target.upstream.type == "anthropic" else "openai"


def client_protocol(suffix: str) -> str:
    if suffix.startswith("/api/"):
        return "ollama"
    if suffix == "/responses":
        return "responses"
    return "anthropic" if suffix == "/messages" else "openai"


def upstream_url(target: Target, suffix: str) -> str:
    """``suffix`` is the OpenAI path after ``/v1`` (e.g. ``/chat/completions``)."""
    return url_for(target.upstream, suffix)


def url_for(upstream: Upstream, suffix: str) -> str:
    assert upstream.base_url is not None
    if upstream.type == "anthropic":
        return f"{upstream.base_url}/v1/messages"
    if upstream.type == "ollama":
        return f"{upstream.base_url}/v1{suffix}"
    return f"{upstream.base_url}{suffix}"


def upstream_headers(
    target: Target, accept: str | None, client_headers: Mapping[str, str] | None = None
) -> dict[str, str]:
    return headers_for(target.upstream, accept, client_headers)


def headers_for(
    upstream: Upstream, accept: str | None, client_headers: Mapping[str, str] | None = None
) -> dict[str, str]:
    headers = {
        "content-type": "application/json",
        "accept": accept or "*/*",
        "accept-encoding": "identity",  # we stream raw bytes straight through
    }
    if upstream.type == "anthropic":
        headers["x-api-key"] = upstream.api_key or ""
        headers["anthropic-version"] = upstream.anthropic_version
        betas = list(upstream.anthropic_beta)
        sent = (client_headers or {}).get("anthropic-beta", "")
        betas += [b.strip() for b in sent.split(",") if b.strip() and b.strip() not in betas]
        if betas:
            headers["anthropic-beta"] = ",".join(betas)
    elif upstream.api_key:
        headers["authorization"] = f"Bearer {upstream.api_key}"
    headers.update(upstream.headers)
    return headers


def _sse_error(message: str, code: str, dialect: str) -> bytes:
    if dialect == "ollama":
        return json.dumps({"error": message}).encode() + b"\n"
    if dialect == "anthropic":
        payload = translate.anthropic_error_body(502, message)
        return f"event: error\ndata: {json.dumps(payload)}\n\n".encode()
    payload = {"error": {"message": message, "type": "api_error", "param": None, "code": code}}
    return f"data: {json.dumps(payload)}\n\n".encode()


def build_upstream_body(target: Target, body: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """The body to send an OpenAI-style upstream, and whether we asked it for streaming usage
    ourselves. When we did, the extra usage-only chunk is removed again before the client."""
    payload = {**body, "model": target.member.model}
    options = body.get("stream_options")
    asked = isinstance(options, dict) and options.get("include_usage") is True
    if body.get("stream") is True and target.upstream.stream_usage and not asked:
        payload["stream_options"] = {
            **(options if isinstance(options, dict) else {}),
            "include_usage": True,
        }
        return payload, True
    return payload, False


@dataclass
class Plan:
    """How one request goes to one member: where, what, and how the reply is converted."""

    url: str
    payload: dict[str, Any]
    strip_usage: bool = False
    client: str = "openai"  # the protocol the client speaks (and so the reply's dialect)
    make_stream: Callable[[], Translator] | None = None
    convert_json: Callable[[Any], Any] | None = None
    convert_error: Callable[[int, Any], Any] | None = None
    cache_style: str = "none"
    translated: bool = False
    #: for multipart uploads: the body to stream (called with the member's model name)
    upload: Upload | None = None
    #: content type of translated streams when it differs from the upstream's (SSE to NDJSON)
    stream_type: str | None = None
    #: a Responses API reply: remember which upstream created it
    remember_response: bool = False


CHAT_SUFFIXES = ("/chat/completions", "/messages")


def _no_equivalent(upstream: str, suffix: str) -> ProxyError:
    return ProxyError(
        400,
        f"Upstream {upstream!r} speaks the Anthropic API, which has no equivalent of /v1{suffix}.",
        code="unsupported_endpoint",
    )


def plan_request(
    runtime: Runtime,
    target: Target,
    *,
    suffix: str,
    body: dict[str, Any],
    router: str,
    session: str | None,
    upload: Upload | None = None,
    slot: int | None = None,
) -> Plan:
    """Translate (if the protocols differ) and apply prompt caching for this member."""
    upstream, model = target.upstream, target.member.model
    client, remote = client_protocol(suffix), upstream_protocol(target)
    strict = runtime.config.adapters.strict
    # OpenAI-style upstreams are always spoken to in chat-completions, whatever the client sent
    url = upstream_url(target, "/chat/completions" if suffix == "/messages" else suffix)
    plan: Plan
    if client == "ollama":
        if upstream.type == "ollama":  # native to native: only the model changes
            return Plan(f"{upstream.base_url}{suffix}", {**body, "model": model}, client="ollama")
        plan = _plan_from_ollama(target, suffix, body, strict=strict)
        _pin_slot(plan, slot)
        return _with_prompt_cache(runtime, plan, target, router, session)
    if client == "responses":
        if remote != "openai":
            raise _no_equivalent(upstream.name, suffix)
        return Plan(
            upstream_url(target, suffix),
            {**body, "model": model},
            client="responses",
            remember_response=body.get("store") is not False,
        )
    if upload is not None:  # audio transcription: bytes pass through, only `model` changes
        if remote != "openai":
            raise _no_equivalent(upstream.name, suffix)
        return Plan(url, {}, upload=upload)
    if remote == "anthropic" and suffix not in CHAT_SUFFIXES:
        raise _no_equivalent(upstream.name, suffix)
    if client == remote == "openai":
        payload, strip = build_upstream_body(target, body)
        plan = Plan(url, payload, strip_usage=strip)
    elif client == remote:  # Anthropic to Anthropic: only the model changes
        plan = Plan(url, {**body, "model": model}, client="anthropic")
    elif client == "openai":  # an OpenAI client, an Anthropic upstream
        if suffix != "/chat/completions":
            raise _no_equivalent(upstream.name, suffix)
        payload = {
            **translate.openai_to_anthropic(
                body, default_max_tokens=upstream.default_max_tokens, strict=strict
            ),
            "model": model,
        }
        options = body.get("stream_options")
        usage = isinstance(options, dict) and options.get("include_usage") is True
        plan = Plan(
            url,
            payload,
            make_stream=lambda: streams.AnthropicToOpenAI(model, include_usage=usage),
            convert_json=translate.anthropic_message_to_openai,
            convert_error=translate.anthropic_error_to_openai,
            translated=True,
        )
    else:  # an Anthropic client, an OpenAI-style upstream
        payload = {**translate.anthropic_to_openai(body, strict=strict), "model": model}
        if payload.get("stream") is True and upstream.stream_usage:
            payload["stream_options"] = {"include_usage": True}
        plan = Plan(
            url,
            payload,
            client="anthropic",
            make_stream=lambda: streams.OpenAIToAnthropic(model),
            convert_json=lambda reply: translate.openai_response_to_anthropic(reply, model),
            convert_error=translate.openai_error_to_anthropic,
            translated=True,
        )
    _pin_slot(plan, slot)
    return _with_prompt_cache(runtime, plan, target, router, session)


def _pin_slot(plan: Plan, slot: int | None) -> None:
    """llama.cpp: keep this session on the slot that holds its prompt cache."""
    if slot is not None and plan.url.endswith(("/chat/completions", "/completions")):
        plan.payload.setdefault("id_slot", slot)
        plan.payload.setdefault("cache_prompt", True)


def _with_prompt_cache(
    runtime: Runtime, plan: Plan, target: Target, router: str, session: str | None
) -> Plan:
    plan.payload, plan.cache_style = promptcache.apply(
        plan.payload,
        upstream=target.upstream,
        model=target.member.model,
        cfg=runtime.config.routers[router].prompt_cache,
        session=session,
        router_key=f"{router}:{target.member.model}",
    )
    return plan


def _plan_from_ollama(target: Target, suffix: str, body: dict[str, Any], *, strict: bool) -> Plan:
    """An Ollama client talking to an OpenAI-style or Anthropic upstream."""
    upstream, member_model = target.upstream, target.member.model or ""
    model = str(body.get("model") or member_model)  # what the client called it, echoed back
    openai_suffix, payload = ollama.to_openai(suffix, body, strict=strict)
    payload["model"] = member_model
    mode = "chat" if suffix == ollama.CHAT else "generate"
    if suffix in (ollama.EMBED, ollama.EMBEDDINGS):
        if upstream.type == "anthropic":
            raise _no_equivalent(upstream.name, openai_suffix)
        legacy = suffix == ollama.EMBEDDINGS
        return Plan(
            upstream_url(target, openai_suffix),
            payload,
            client="ollama",
            convert_json=lambda reply: ollama.embeddings_to_ollama(reply, model, legacy=legacy),
            convert_error=ollama.error_to_ollama,
            translated=True,
        )
    if upstream.type == "anthropic":
        converted = translate.openai_to_anthropic(
            payload, default_max_tokens=upstream.default_max_tokens, strict=strict
        )
        return Plan(
            upstream_url(target, openai_suffix),
            {**converted, "model": member_model},
            client="ollama",
            make_stream=lambda: streams.Chain(
                streams.AnthropicToOpenAI(model, include_usage=True),
                streams.OpenAIToOllama(model, mode),
            ),
            convert_json=lambda reply: ollama.chat_to_ollama(
                translate.anthropic_message_to_openai(reply), model, mode
            ),
            convert_error=ollama.error_to_ollama,
            translated=True,
            stream_type=NDJSON_TYPE,
        )
    if payload.get("stream") is True and upstream.stream_usage:
        payload["stream_options"] = {"include_usage": True}
    return Plan(
        upstream_url(target, openai_suffix),
        payload,
        client="ollama",
        make_stream=lambda: streams.OpenAIToOllama(model, mode),
        convert_json=lambda reply: ollama.chat_to_ollama(reply, model, mode),
        convert_error=ollama.error_to_ollama,
        translated=True,
        stream_type=NDJSON_TYPE,
    )


async def open_upstream(
    runtime: Runtime,
    target: Target,
    plan: Plan,
    *,
    accept: str | None,
    client_headers: Mapping[str, str] | None = None,
) -> httpx.Response:
    """Send the request and return as soon as response headers arrive (body not yet read)."""
    upstream = target.upstream
    timeouts = upstream.timeout
    client = runtime.clients.get(upstream.name)
    if client is None:  # removed by a config reload after the slot was granted
        raise UpstreamFailure(
            502,
            f"Upstream {upstream.name!r} was removed from the configuration.",
            type="api_error",
            code="upstream_removed",
        )
    headers = upstream_headers(target, accept, client_headers)
    content: Any = json.dumps(plan.payload).encode()
    if plan.upload is not None:
        content = plan.upload.chunks(target.member.model or "")
        headers["content-type"] = f"multipart/form-data; boundary={plan.upload.boundary.decode()}"
        if (length := plan.upload.length_for(target.member.model or "")) is not None:
            headers["content-length"] = str(length)
    request = client.build_request(
        "POST",
        plan.url,
        content=content,
        headers=headers,
        timeout=httpx.Timeout(
            connect=timeouts.connect, read=timeouts.first_byte, write=30.0, pool=10.0
        ),
    )
    try:
        return await client.send(request, stream=True)
    except httpx.TimeoutException as exc:
        what = "connect to" if isinstance(exc, httpx.ConnectTimeout) else "get a response from"
        raise UpstreamFailure(
            504,
            f"Timed out trying to {what} upstream {upstream.name!r}.",
            type="api_error",
            code="upstream_timeout",
        ) from exc
    except httpx.HTTPError as exc:
        raise UpstreamFailure(
            502,
            f"Could not reach upstream {upstream.name!r}: {type(exc).__name__}.",
            type="api_error",
            code="upstream_unreachable",
        ) from exc


@dataclass
class Tracking:
    """Everything the relay needs to report on a request when it ends."""

    runtime: Runtime
    trace: Trace
    tap: BodyTap | None
    suffix: str
    key: str
    group: str
    router: str
    estimate_prompt: Callable[[], Awaitable[int]]


class RelayResponse(StreamingResponse):
    """Streams an upstream response to the client and then frees everything it holds.

    The slot and the upstream connection are released in ``__call__``'s ``finally``, which runs
    however the response ends: finished, upstream failure, client disconnect, or the response
    never starting at all. (A generator's own ``finally`` would not run in the last case.)
    """

    def __init__(
        self,
        response: httpx.Response,
        lease: Lease,
        *,
        tracking: Tracking,
        plan: Plan,
        request_id: str,
        attempt: int,
        started: float,
        sent_at: float,
        notes: list[str],
        report: Callable[[bool, str | None], None],
    ) -> None:
        self._upstream_response = response
        self._lease = lease
        self.on_release: Callable[[], None] | None = None
        self._tracking = tracking
        self._request_id = request_id
        self._attempt = attempt
        self._started = started
        self._sent_at = sent_at  # when the request went to the upstream
        self._notes = notes
        self._report = report
        self._error: str | None = None
        self._first_byte_sent = False
        self._ttft: float | None = None
        self._published_tokens = 0
        self._last_rate_at = 0.0
        self._outcome = "cancelled"  # until the body finishes or fails
        content_type = response.headers.get("content-type", "")
        self._is_sse = "text/event-stream" in content_type
        self._is_ndjson = "ndjson" in content_type or "jsonl" in content_type
        self._streaming = self._is_sse or self._is_ndjson
        opaque = content_type.startswith(("audio/", "video/", "application/octet-stream"))
        tap = tracking.tap
        capture_text = (
            tap is not None
            and response.status_code < 400
            and (tracking.suffix not in NO_OUTPUT_SUFFIXES or tracking.suffix in EMBEDDING_SUFFIXES)
        )
        self._dialect = plan.client
        self._translator = self._pick_translator(plan, response.status_code)
        self._observer = ResponseObserver(
            sse=self._streaming and plan.client != "ollama",
            ndjson=self._streaming and plan.client == "ollama",
            opaque=opaque,
            strip_usage=plan.strip_usage,
            want_text=capture_text,
            on_text=tap.delta if tap is not None else None,
            dialect=plan.client,
            on_response_id=self._remember_response if plan.remember_response else None,
        )
        headers = {
            name: value
            for name in PASSTHROUGH_RESPONSE_HEADERS
            if (value := response.headers.get(name)) is not None
        }
        if plan.stream_type and self._is_sse and response.status_code < 400:
            headers["content-type"] = plan.stream_type  # we turn SSE into NDJSON for the client
        headers["x-attorouter-request-id"] = request_id
        headers["x-attorouter-upstream"] = lease.target.upstream.name
        super().__init__(self._body(), status_code=response.status_code, headers=headers)

    def _remember_response(self, response_id: str) -> None:
        t = self._tracking
        t.runtime.response_pins.put(response_id, self._lease.target.upstream.name, t.group, t.key)

    def _pick_translator(self, plan: Plan, status: int) -> Translator:
        if status < 400:
            if self._streaming and plan.make_stream is not None:
                return plan.make_stream()
            if not self._streaming and plan.convert_json is not None:
                return JsonTranslator(plan.convert_json)
        elif plan.convert_error is not None and not self._streaming:
            convert = plan.convert_error
            return JsonTranslator(lambda body: convert(status, body))
        return Translator()

    def _mark_first_byte(self) -> None:
        if self._first_byte_sent:
            return
        self._first_byte_sent = True
        t = self._tracking
        t.runtime.monitor.update(t.trace, "streaming", "streaming")

    def _check_first_token(self) -> None:
        """Time to first token: from sending the request to the first generated content of a
        stream. A reply that isn't streamed has no first token to time."""
        at = self._observer.first_content_at
        if self._ttft is not None or at is None:
            return
        self._ttft = max(at - self._sent_at, 0.0)
        tokens = max(self._observer.events, 1)
        self._published_tokens = tokens
        self._last_rate_at = time.monotonic()
        t = self._tracking
        t.runtime.monitor.update(
            t.trace,
            ttft_ms=round(self._ttft * 1000, 1),
            sent_since=None,
            generating_since=time.time(),
            completion_tokens=tokens,
            estimated=True,
        )

    def _publish_live_rate(self) -> None:
        """Push a throttled out-token estimate so the monitor can tick live tok/s."""
        if not self._streaming or self._ttft is None:
            return
        tokens = self._observer.events
        if tokens <= self._published_tokens:
            return
        now = time.monotonic()
        if now - self._last_rate_at < 0.25 and tokens - self._published_tokens < 8:
            return
        self._published_tokens = tokens
        self._last_rate_at = now
        t = self._tracking
        t.runtime.monitor.update(t.trace, completion_tokens=tokens, estimated=True)

    async def _body(self) -> AsyncIterator[bytes]:
        upstream = self._lease.target.upstream
        timeouts = upstream.timeout
        chunks = self._upstream_response.aiter_raw()
        deadline = time.monotonic() + timeouts.total
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("total timeout")
                async with asyncio.timeout(min(timeouts.idle, remaining)):
                    chunk = await anext(chunks, None)
                if chunk is None:
                    break
                out = self._observer.feed(self._translator.feed(chunk))
                self._check_first_token()
                self._publish_live_rate()
                if out:
                    self._mark_first_byte()
                    yield out
            converted = self._translator.finish()
            tail = (self._observer.feed(converted) if converted else b"") + self._observer.finish()
            self._check_first_token()
            self._publish_live_rate()
            if tail:
                yield tail
            self._outcome = "ok"
        except (TimeoutError, httpx.HTTPError) as exc:
            self._outcome = "error"
            self._error = (
                "stream stalled" if isinstance(exc, TimeoutError) else "stream failed mid-response"
            )
            code = "upstream_timeout" if isinstance(exc, TimeoutError) else "upstream_error"
            if self._streaming:
                yield _sse_error(
                    f"Upstream {upstream.name!r} failed mid-stream.", code, self._dialect
                )

    def _report_health(self) -> None:
        """Feed the passive health check: 5xx and broken streams count against the upstream."""
        status = self._upstream_response.status_code
        reason = None
        if status >= 500:
            reason = "http_5xx"
            self._report(False, f"HTTP {status}")
        elif self._outcome == "error":
            reason = "stream_stalled" if self._error == "stream stalled" else "stream_failed"
            self._report(False, self._error)
        elif self._outcome == "ok":
            self._report(True, None)
        if reason is not None:
            t = self._tracking
            t.runtime.metrics.inc(
                "attorouter_upstream_failures_total",
                {
                    "upstream": self._lease.target.upstream.name,
                    "model": t.group,
                    "reason": reason,
                },
            )

    async def _finalize(self) -> None:
        """Record what happened: monitor row, usage statistics, and the end of the body stream."""
        t = self._tracking
        status = self._upstream_response.status_code
        observer = self._observer
        upstream = self._lease.target.upstream.name

        usage = observer.usage
        estimated = usage is None
        if usage is not None:
            prompt, completion, cached = (
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.cached_tokens,
            )
        else:
            try:
                prompt = await t.estimate_prompt()
            except Exception:  # an estimate must never break a response
                prompt = 0
            if t.suffix in NO_OUTPUT_SUFFIXES:
                completion = 0
            elif self._streaming:
                completion = observer.events
            else:
                completion = math.ceil(observer.json_text_chars / CHARS_PER_TOKEN)
            cached = 0

        failed = self._outcome == "error" or status >= 400
        cancelled = self._outcome == "cancelled"
        if cancelled:
            state, detail = "cancelled", "cancelled (the client went away)"
        elif self._outcome == "error":
            state, detail = "failed", f"failed: {self._error}"
        elif status >= 400:
            state, detail = "failed", f"failed: upstream returned HTTP {status}"
        else:
            state, detail = "completed", "completed"

        counters = {
            "requests": 1,
            "failed": int(failed and not cancelled),
            "cancelled": int(cancelled),
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "cached_tokens": cached,
            "estimated": int(estimated),
        }
        metrics = t.runtime.metrics
        labels = {"model": t.group, "upstream": upstream}
        who = {**labels, "key": t.key, "router": t.router}
        outcome = "cancelled" if cancelled else "failed" if failed else "ok"
        metrics.inc("attorouter_requests_total", {**who, "outcome": outcome})
        for kind, count in (("prompt", prompt), ("completion", completion), ("cached", cached)):
            if count:
                metrics.inc("attorouter_tokens_total", {**who, "type": kind}, count)
        if estimated:
            metrics.inc("attorouter_estimated_requests_total", who)
        metrics.observe(
            "attorouter_request_duration_seconds", labels, time.monotonic() - self._started
        )
        if self._ttft is not None:
            metrics.observe("attorouter_time_to_first_token_seconds", labels, self._ttft)
        t.runtime.limiter.charge(t.key, prompt + completion)
        stats = t.runtime.stats
        if stats is not None:
            stats.record_request(key=t.key, group=t.group, router=t.router, counters=counters)
            stats.record("upstream", upstream, counters)
        if t.tap is not None:
            t.tap.end(observer.finish_reason, self._error if failed else None)
        t.runtime.monitor.finish(
            t.trace,
            state,
            detail,
            prompt_tokens=prompt,
            completion_tokens=completion,
            cached_tokens=cached or None,
            estimated=estimated,
            generating_since=None,
            finish_reason=observer.finish_reason,
            error=self._error,
        )

    async def __call__(
        self, scope: Scope | MutableMapping[str, Any], receive: Receive, send: Send
    ) -> None:
        try:
            await super().__call__(scope, receive, send)  # type: ignore[arg-type]
        finally:
            with anyio.CancelScope(shield=True):
                await self._upstream_response.aclose()
                self._lease.release()
                if self.on_release is not None:
                    self.on_release()
                self._report_health()
                try:
                    await self._finalize()
                except Exception:  # bookkeeping must never take a request down
                    log.exception("could not record request %s", self._request_id)
            t = self._tracking
            log.info(
                "request id=%s key=%s model=%s upstream=%s status=%s outcome=%s attempt=%d ms=%d%s",
                self._request_id,
                t.key,
                t.group,
                self._lease.target.upstream.name,
                self._upstream_response.status_code,
                self._outcome,
                self._attempt,
                (time.monotonic() - self._started) * 1000,
                f" skipped=[{'; '.join(self._notes)}]" if self._notes else "",
            )
