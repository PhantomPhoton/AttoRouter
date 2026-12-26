"""Client-facing OpenAI-compatible endpoints."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from functools import partial
from typing import Any

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask
from starlette.requests import ClientDisconnect

from ..config.schema import ModelGroup
from ..config.types import DEFAULT_MAX_REQUEST_SIZE, format_size
from ..core import Runtime
from ..core.budget import BufferHold
from ..core.capabilities import required as required_capabilities
from ..core.context import Assessment, assess, count_prompt, extract_prompt, output_budget
from ..core.errors import ProxyError
from ..core.monitor import BodyTap, Trace, describe_endpoint
from ..core.ratelimit import RateLimited
from ..core.scheduler import Lease, Waiter
from .auth import Principal, authenticate
from .forward import (
    FAILURE_REASONS,
    PASSTHROUGH_RESPONSE_HEADERS,
    RelayResponse,
    Tracking,
    UpstreamFailure,
    headers_for,
    open_upstream,
    plan_request,
    url_for,
)
from .session import session_id
from .upload import Upload, read_upload

log = logging.getLogger("attorouter.request")

DISCONNECT_POLL = 0.25
PRIORITY_HEADER = "x-attorouter-priority"
#: What /api/version reports: the Ollama release whose API this speaks.
OLLAMA_COMPAT_VERSION = "0.9.0"


def new_request_id() -> str:
    return "req_" + uuid.uuid4().hex[:24]


def model_not_found(name: str) -> ProxyError:
    return ProxyError(
        404,
        f"The model {name!r} does not exist or you do not have access to it.",
        code="model_not_found",
    )


def ollama_name(runtime: Runtime, suffix: str, name: str) -> str:
    """Ollama clients say ``model:latest`` for a model that has no tag."""
    if suffix.startswith("/api/") and name not in runtime.groups and name.endswith(":latest"):
        bare = name[: -len(":latest")]
        if bare in runtime.groups:
            return bare
    return name


def _group_for(runtime: Runtime, principal: Principal, name: str) -> ModelGroup:
    group = runtime.groups.get(name)
    if group is None or not principal.allows(name):
        raise model_not_found(name)
    return group


def effective_priority(request: Request, principal: Principal) -> int:
    """The key's priority, which a client may lower (never raise) with a header."""
    raw = request.headers.get(PRIORITY_HEADER)
    if raw is not None:
        try:
            return min(principal.priority, int(raw))
        except ValueError:
            raise ProxyError(
                400, f"{PRIORITY_HEADER} must be an integer.", code="invalid_priority"
            ) from None
    return principal.priority


async def _client_gone(request: Request) -> None:
    while not await request.is_disconnected():  # noqa: ASYNC110 (no ASGI event to wait on)
        await asyncio.sleep(DISCONNECT_POLL)


async def wait_for_slot(request: Request, runtime: Runtime, waiter: Waiter) -> Lease | None:
    """Wait for the scheduler, giving up (and freeing the queue spot) if the client leaves."""
    scheduler = runtime.scheduler
    if waiter.future.done():
        return await scheduler.acquire(waiter)
    acquire = asyncio.ensure_future(scheduler.acquire(waiter))
    watcher = asyncio.ensure_future(_client_gone(request))
    try:
        done, _ = await asyncio.wait({acquire, watcher}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        watcher.cancel()
        if not acquire.done():
            acquire.cancel()
            scheduler.cancel(waiter)
    if acquire in done:
        return acquire.result()  # a lease, or the 503 that ended the wait
    return None


def build_router(runtime: Runtime) -> APIRouter:
    router = APIRouter()

    def begin(request: Request) -> tuple[str, Principal]:
        request_id = new_request_id()
        request.state.request_id = request_id
        return request_id, authenticate(request, runtime)

    def largest_request() -> int:
        """The router is not known until the body is read: allow the largest any router takes."""
        sizes = [r.max_request_size for r in runtime.config.routers.values()]
        return max(sizes, default=DEFAULT_MAX_REQUEST_SIZE)

    def check_size(group: ModelGroup, size: int) -> None:
        router = runtime.config.routers[group.router]
        if size > router.max_request_size:
            raise ProxyError(
                413,
                f"Request body is {size} bytes; router {group.router!r} accepts at most "
                f"{format_size(router.max_request_size)}.",
                code="request_too_large",
            )

    def hold_body(group: ModelGroup, size: int) -> BufferHold:
        router = runtime.config.routers[group.router]
        return runtime.buffer_budget.take(group.router, size, router.buffer_budget)

    async def read_json(request: Request) -> dict[str, Any]:
        limit = largest_request()
        declared = request.headers.get("content-length")
        if declared is not None and declared.isdigit() and int(declared) > limit:
            raise ProxyError(413, "Request body is too large.", code="request_too_large")
        chunks = bytearray()
        async for chunk in request.stream():
            chunks += chunk
            if len(chunks) > limit:
                raise ProxyError(413, "Request body is too large.", code="request_too_large")
        raw = bytes(chunks)
        request.state.body_size = len(raw)
        try:
            body = json.loads(raw)
        except ValueError as exc:
            raise ProxyError(400, "Request body is not valid JSON.", code="invalid_json") from exc
        if not isinstance(body, dict):
            raise ProxyError(400, "Request body must be a JSON object.", code="invalid_json")
        return body

    async def assess_context(group: ModelGroup, suffix: str, body: dict[str, Any]) -> Assessment:
        """Work out what the request needs and reject it if no member could ever take it."""
        candidates = runtime.candidates(group)
        if not candidates:
            raise ProxyError(
                503,
                f"Model {group.name!r} has no usable upstream (its router does not "
                "route to any of its members).",
                type="api_error",
                code="no_available_upstream",
            )
        check = runtime.config.routers[group.router].context_check
        window_of = runtime.scheduler.window_of
        input_of = runtime.scheduler.input_of
        if check.enabled:
            assessment = await assess(
                runtime.tokenizers,
                [
                    (
                        t.upstream.name,
                        None if (w := window_of(t)) is None else w.total,
                        None if w is None else w.max_input,
                        t.member.tokenizer or "estimate",
                    )
                    for t in candidates
                ],
                suffix=suffix,
                body=body,
                margin=check.margin,
                default_output=check.default_output,
            )
        else:
            assessment = Assessment(output=output_budget(suffix, body, check.default_output))
        if assessment.prompt is None:
            # context check skipped counting (off, or no known windows): still estimate for monitor
            spec = next((t.member.tokenizer or "estimate" for t in candidates), "estimate")
            assessment.prompt = await count_prompt(
                runtime.tokenizers, spec, extract_prompt(suffix, body)
            )
        runtime.scheduler.require(assessment, group, required_capabilities(suffix, body))
        if all(
            not assessment.fits(t.upstream.name, input_of(t, assessment.output)) for t in candidates
        ):
            if not assessment.lacking:
                largest = max(input_of(t, assessment.output) or 0 for t in candidates)
                need = min(assessment.needs[t.upstream.name] for t in candidates)
                raise ProxyError(
                    400,
                    f"This request needs about {need} input tokens (with {assessment.output} "
                    f"reserved for the reply), but the largest input context available for "
                    f"model {group.name!r} is {largest} tokens.",
                    code="context_length_exceeded",
                )
            needs = ", ".join(sorted(assessment.required))
            reasons = "; ".join(assessment.skipped_notes())
            raise ProxyError(
                400,
                f"Model {group.name!r} has no member that can take this request"
                + (f" (it needs {needs}): {reasons}." if needs else f": {reasons}."),
                code="unsupported_capability",
            )
        return assessment

    def pinned_exclusions(
        group: ModelGroup, principal: Principal, body: dict[str, Any]
    ) -> frozenset[str]:
        """For a follow-up Responses request: every member except the upstream that holds the
        previous response. The state lives only there, so it is the one place that can serve it."""
        if body.get("conversation") not in (None, ""):
            raise ProxyError(
                400,
                "The 'conversation' parameter is not supported; use 'previous_response_id'.",
                code="unsupported_feature",
            )
        previous = body.get("previous_response_id")
        if previous is None:
            return frozenset()
        if not isinstance(previous, str) or not previous:
            raise ProxyError(
                400, "previous_response_id must be a response id.", code="invalid_request"
            )
        pin = runtime.response_pins.get(previous)
        if pin is None or pin.owner != principal.name:  # another key's id looks like no id
            if pin is None and runtime.config.response_pins.unknown_id == "route":
                return frozenset()
            raise ProxyError(
                404,
                f"Previous response with id {previous!r} not found.",
                code="previous_response_not_found",
            )
        if pin.upstream not in runtime.upstreams:
            raise ProxyError(
                404,
                f"Previous response {previous!r} lives on upstream {pin.upstream!r}, which is "
                "no longer configured.",
                code="previous_response_not_found",
            )
        members = {m.upstream for m in group.members}
        if pin.upstream not in members:
            raise ProxyError(
                400,
                f"Previous response {previous!r} lives on upstream {pin.upstream!r}, which does "
                f"not serve model {group.name!r}.",
                code="previous_response_wrong_model",
            )
        return frozenset(members - {pin.upstream})

    async def handle(
        request: Request, suffix: str, kind: str, *, multipart: bool = False
    ) -> Response:
        started = time.monotonic()
        request_id, principal = begin(request)
        upload: Upload | None = None
        if multipart:
            declared = request.headers.get("content-length")
            upload = await read_upload(
                request.stream(),
                request.headers.get("content-type", ""),
                int(declared) if declared is not None and declared.isdigit() else None,
                max_head=largest_request(),
            )
            body: dict[str, Any] = {"model": upload.model}
        else:
            body = await read_json(request)
        model = body.get("model")
        if not isinstance(model, str) or not model:
            raise ProxyError(400, "Missing required field 'model'.", code="missing_model")
        group = _group_for(runtime, principal, ollama_name(runtime, suffix, model))
        if group.kind is not None and kind not in group.kind:
            raise ProxyError(
                400,
                f"The model {model!r} cannot be used with this endpoint "
                f"(it serves: {', '.join(group.kind)}).",
                code="model_kind_mismatch",
            )
        priority = effective_priority(request, principal)
        router = runtime.config.routers[group.router]
        hold: BufferHold | None = None

        monitor, stats = runtime.monitor, runtime.stats
        endpoint, api = describe_endpoint(suffix)
        trace = monitor.begin(
            Trace(
                id=request_id,
                key=principal.name,
                model=group.name,
                router=group.router,
                priority=priority,
                endpoint=endpoint,
                api=api,
                needs=sorted(required_capabilities(suffix, body)),
                # Ollama streams unless told not to; the others only when asked
                stream=bool(body.get("stream", api == "ollama" and kind == "chat")),
            )
        )
        capture = principal.key is not None and principal.key.capture_bodies
        tap = monitor.tap_for(trace, capture)
        if tap is not None:
            tap.request(body)

        def record_rejection(*, cancelled: bool) -> None:
            runtime.metrics.inc(
                "attorouter_requests_total",
                {
                    "key": principal.name,
                    "model": group.name,
                    "router": group.router,
                    "upstream": "",
                    "outcome": "cancelled" if cancelled else "rejected",
                },
            )
            if stats is not None:
                stats.record_request(
                    key=principal.name,
                    group=group.name,
                    router=group.router,
                    counters={
                        "requests": 1,
                        "cancelled": int(cancelled),
                        "failed": int(not cancelled),
                    },
                )

        try:
            if upload is not None:
                declared_size = upload.declared_length
                check_size(group, declared_size if declared_size is not None else upload.size)
                # reserve before reading the rest, so concurrent uploads cannot overrun the budget
                reserved = declared_size if declared_size is not None else router.max_request_size
                hold = hold_body(group, reserved)
                size = await upload.retain(router.max_request_size)
                if size != reserved:
                    hold.release()
                    hold = hold_body(group, size)
            else:
                size = getattr(request.state, "body_size", 0)
                check_size(group, size)
                hold = hold_body(group, size)
            if principal.key is not None:
                try:
                    runtime.limiter.check(principal.key)
                except RateLimited as exc:
                    runtime.metrics.inc(
                        "attorouter_rate_limited_total",
                        {"key": principal.name, "limit": exc.limit},
                    )
                    raise
            response = await dispatch(
                request,
                suffix,
                body,
                group,
                principal,
                trace,
                tap,
                priority,
                started,
                request_id,
                upload,
            )
            if isinstance(response, RelayResponse):
                response.on_release = hold.release
            else:
                hold.release()
            return response
        except ClientDisconnect:  # the client hung up in the middle of an upload
            if hold is not None:
                hold.release()
            record_rejection(cancelled=True)
            monitor.finish(trace, "cancelled", "cancelled (the client went away)")
            return Response(status_code=499)
        except ProxyError as exc:
            if hold is not None:
                hold.release()
            record_rejection(cancelled=False)
            monitor.finish(trace, "failed", f"failed: {exc.message}", error=exc.code)
            if tap is not None:
                tap.end(None, exc.message)
            raise
        except asyncio.CancelledError:
            if hold is not None:
                hold.release()
            record_rejection(cancelled=True)
            monitor.finish(trace, "cancelled", "cancelled (the client went away)")
            if tap is not None:
                tap.end(None, "cancelled")
            raise
        except BaseException:
            if hold is not None:
                hold.release()
            raise

    async def dispatch(
        request: Request,
        suffix: str,
        body: dict[str, Any],
        group: ModelGroup,
        principal: Principal,
        trace: Trace,
        tap: BodyTap | None,
        priority: int,
        started: float,
        request_id: str,
        upload: Upload | None = None,
    ) -> Response:
        monitor, stats = runtime.monitor, runtime.stats
        assessment = await assess_context(group, suffix, body)
        notes = assessment.skipped_notes()
        if assessment.prompt is not None:
            # show ~in while queued / in flight; real usage replaces it when the reply finishes
            monitor.update(trace, prompt_tokens=assessment.prompt, estimated=True)

        retry = runtime.config.routers[group.router].retry
        owner_limit = principal.key.max_concurrent if principal.key is not None else None
        scheduler = runtime.scheduler
        session = session_id(
            runtime.config.routers[group.router].session_affinity,
            headers=request.headers,
            body=body,
            group=group.name,
            owner=principal.name,
        )
        placement: list[dict[str, Any]] = []
        targets = scheduler.candidates(group)
        if assessment.needs:
            need = max(assessment.needs.values())
            placement.append(
                {
                    "requirement": f"Input context (~{need:,} tokens)",
                    "providers": [
                        target.upstream.name
                        for target in targets
                        if assessment.fits(
                            target.upstream.name, scheduler.input_of(target, assessment.output)
                        )
                    ],
                }
            )
        for capability in sorted(assessment.required):
            placement.append(
                {
                    "requirement": f"{capability} capability",
                    "providers": [
                        target.upstream.name
                        for target in targets
                        if capability not in assessment.lacking.get(
                            target.upstream.name, frozenset()
                        )
                    ],
                }
            )
        affinity = runtime.config.routers[group.router].session_affinity
        if session is not None and affinity.enabled:
            pin = next(
                (
                    (upstream, idle)
                    for router_name, group_name, session_key, upstream, idle
                    in scheduler.pins.entries()
                    if (router_name, group_name, session_key)
                    == (group.router, group.name, session)
                ),
                None,
            )
            if pin is not None and pin[1] < affinity.ttl:
                placement.append(
                    {
                        "requirement": "Session affinity preference",
                        "providers": [pin[0]],
                        "expires_at": time.time() + affinity.ttl - pin[1],
                    }
                )
        monitor.update(trace, placement=placement)
        exclude: frozenset[str] = (
            pinned_exclusions(group, principal, body) if suffix == "/responses" else frozenset()
        )
        failure: ProxyError | None = None

        def count_failure(upstream: str, reason: str) -> None:
            runtime.metrics.inc(
                "attorouter_upstream_failures_total",
                {"upstream": upstream, "model": group.name, "reason": reason},
            )

        for attempt in range(1, retry.attempts + 2):
            waiter = scheduler.submit(
                group,
                owner=principal.name,
                owner_limit=owner_limit,
                priority=priority,
                assessment=assessment,
                exclude=exclude,
                trace=trace,
                session=session,
            )
            lease = await wait_for_slot(request, runtime, waiter)
            if lease is None:
                log.info(
                    "request id=%s key=%s model=%s client left while queued",
                    request_id,
                    principal.name,
                    group.name,
                )
                runtime.metrics.inc(
                    "attorouter_requests_total",
                    {
                        "key": principal.name,
                        "model": group.name,
                        "router": group.router,
                        "upstream": "",
                        "outcome": "cancelled",
                    },
                )
                if stats is not None:
                    stats.record_request(
                        key=principal.name,
                        group=group.name,
                        router=group.router,
                        counters={"requests": 1, "cancelled": 1},
                    )
                monitor.finish(trace, "cancelled", "cancelled while queued (the client went away)")
                return Response(status_code=499)

            target = lease.target
            runtime.metrics.observe(
                "attorouter_queue_wait_seconds",
                {"model": group.name},
                time.monotonic() - waiter.enqueued,
            )
            # the upstream and model have their own columns: say only how it was chosen
            how = ["session affinity"] if lease.affinity else []
            if lease.slot is not None:
                reused = ", its cached slot" if lease.slot_reused else ""
                how.append(f"slot {lease.slot}{reused}")
            monitor.update(
                trace,
                "routed",
                "routed" + (f" ({', '.join(how)})" if how else ""),
                upstream=target.upstream.name,
                upstream_model=target.member.model,
                upstream_type=target.upstream.type,
                queue_pos=None,
                queued_ms=round((time.monotonic() - waiter.enqueued) * 1000, 1),
                queued_since=None,
                attempts=attempt,
            )
            try:
                plan = plan_request(
                    runtime,
                    target,
                    suffix=suffix,
                    body=body,
                    router=group.router,
                    session=session,
                    upload=upload,
                    slot=lease.slot,
                )
                sent_at = time.monotonic()  # the time to first token runs from here
                if trace.stream:
                    monitor.update(trace, sent_since=time.time())
                upstream_response = await open_upstream(
                    runtime,
                    target,
                    plan,
                    accept=request.headers.get("accept"),
                    client_headers=request.headers,
                )
            except UpstreamFailure as exc:
                lease.release()
                runtime.health.record_request(target.upstream.name, False, exc.code)
                count_failure(target.upstream.name, FAILURE_REASONS.get(exc.code or "", "error"))
                failure = exc
                reason = exc.code or "upstream failure"
            except BaseException:
                lease.release()
                raise
            else:
                more = (
                    attempt <= retry.attempts
                    and (upload is None or upload.replayable)
                    and scheduler.retryable(group, exclude | {target.upstream.name}, assessment)
                )
                status = upstream_response.status_code
                # Another member may still succeed (context, unloaded model, overload, …).
                # 4xx is not a health demotion; 5xx / Anthropic 429 still are.
                retry_status = status >= 400
                blame_health = status >= 500 or (
                    target.upstream.type == "anthropic" and status == 429
                )
                if retry_status and more:
                    await upstream_response.aclose()
                    lease.release()
                    if blame_health:
                        runtime.health.record_request(target.upstream.name, False, f"HTTP {status}")
                    if status == 429 and target.upstream.type == "anthropic":
                        reason_label = "http_429"
                    elif status >= 500:
                        reason_label = "http_5xx"
                    else:
                        reason_label = "http_4xx"
                    count_failure(target.upstream.name, reason_label)
                    failure = None
                    reason = f"HTTP {status}"
                else:
                    member_tokenizer = target.member.tokenizer or "estimate"

                    async def estimate_prompt(tokenizer: str = member_tokenizer) -> int:
                        return await count_prompt(
                            runtime.tokenizers, tokenizer, extract_prompt(suffix, body)
                        )

                    return RelayResponse(
                        upstream_response,
                        lease,
                        tracking=Tracking(
                            runtime=runtime,
                            trace=trace,
                            tap=tap,
                            suffix=suffix,
                            key=principal.name,
                            group=group.name,
                            router=group.router,
                            estimate_prompt=estimate_prompt,
                        ),
                        plan=plan,
                        request_id=request_id,
                        attempt=attempt,
                        started=started,
                        sent_at=sent_at,
                        notes=notes,
                        report=partial(runtime.health.record_request, target.upstream.name),
                    )
            if stats is not None:
                stats.record("upstream", target.upstream.name, {"requests": 1, "failed": 1})
            will_retry = (
                attempt <= retry.attempts
                and (upload is None or upload.replayable)
                and scheduler.retryable(group, exclude | {target.upstream.name}, assessment)
            )
            log.info(
                "request id=%s key=%s model=%s upstream=%s attempt=%d failed before first byte; %s",
                request_id,
                principal.name,
                group.name,
                target.upstream.name,
                attempt,
                "retrying elsewhere" if will_retry else "giving up",
            )
            exclude |= {target.upstream.name}
            if not will_retry:
                break
            monitor.update(
                trace,
                "queued",
                f"retrying on another upstream after a failure ({reason})",
                queued_since=time.time(),  # a fresh wait for the next attempt
                queued_ms=None,
                sent_since=None,
                ttft_ms=None,
                generating_since=None,
                completion_tokens=None,
            )

        assert failure is not None  # HTTP errors with more attempts leave it None and loop
        runtime.metrics.inc(
            "attorouter_requests_total",
            {
                "key": principal.name,
                "model": group.name,
                "router": group.router,
                "upstream": target.upstream.name,
                "outcome": "failed",
            },
        )
        raise failure

    @router.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await handle(request, "/chat/completions", "chat")

    @router.post("/v1/completions")
    async def completions(request: Request) -> Response:
        return await handle(request, "/completions", "chat")

    @router.post("/v1/messages")
    async def messages(request: Request) -> Response:
        return await handle(request, "/messages", "chat")

    @router.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request) -> JSONResponse:
        _, principal = begin(request)
        body = await read_json(request)
        model = body.get("model")
        if not isinstance(model, str) or not model:
            raise ProxyError(400, "Missing required field 'model'.", code="missing_model")
        group = _group_for(runtime, principal, model)
        check_size(group, getattr(request.state, "body_size", 0))
        candidates = runtime.candidates(group)
        tokenizer = (candidates[0].member.tokenizer if candidates else None) or "estimate"
        tokens = await count_prompt(
            runtime.tokenizers, tokenizer, extract_prompt("/messages", body)
        )
        return JSONResponse({"input_tokens": tokens})

    @router.post("/v1/embeddings")
    async def embeddings(request: Request) -> Response:
        return await handle(request, "/embeddings", "embedding")

    @router.post("/v1/rerank")
    async def rerank(request: Request) -> Response:
        return await handle(request, "/rerank", "rerank")

    @router.post("/v1/audio/transcriptions")
    async def transcriptions(request: Request) -> Response:
        return await handle(request, "/audio/transcriptions", "transcription", multipart=True)

    @router.post("/v1/responses")
    async def responses(request: Request) -> Response:
        return await handle(request, "/responses", "chat")

    async def pinned_call(request: Request, method: str, response_id: str, tail: str) -> Response:
        """Fetch, delete or cancel a stored response: only its upstream can answer, and no slot
        is needed because these are bookkeeping calls, not inference."""
        request_id, principal = begin(request)
        pin = runtime.response_pins.get(response_id)
        upstream = runtime.upstreams.get(pin.upstream) if pin is not None else None
        client = runtime.clients.get(pin.upstream) if pin is not None else None
        if (
            pin is None
            or pin.owner != principal.name
            or not principal.allows(pin.group)
            or upstream is None
            or client is None
        ):
            raise ProxyError(
                404, f"Response with id {response_id!r} not found.", code="response_not_found"
            )
        url = url_for(upstream, f"/responses/{response_id}{tail}")
        if request.url.query:
            url += f"?{request.url.query}"
        timeouts = upstream.timeout
        upstream_request = client.build_request(
            method,
            url,
            headers=headers_for(upstream, request.headers.get("accept"), request.headers),
            timeout=httpx.Timeout(
                connect=timeouts.connect, read=timeouts.first_byte, write=30.0, pool=10.0
            ),
        )
        try:
            reply = await client.send(upstream_request, stream=True)
        except httpx.HTTPError as exc:
            raise ProxyError(
                504 if isinstance(exc, httpx.TimeoutException) else 502,
                f"Could not reach upstream {upstream.name!r}: {type(exc).__name__}.",
                type="api_error",
                code="upstream_unreachable",
            ) from exc
        if method == "DELETE" and reply.status_code < 300:
            runtime.response_pins.delete(response_id)
        headers = {
            name: value
            for name in PASSTHROUGH_RESPONSE_HEADERS
            if (value := reply.headers.get(name)) is not None
        }
        headers["x-attorouter-request-id"] = request_id
        headers["x-attorouter-upstream"] = upstream.name
        return StreamingResponse(
            reply.aiter_raw(),
            status_code=reply.status_code,
            headers=headers,
            background=BackgroundTask(reply.aclose),
        )

    @router.get("/v1/responses/{response_id}")
    async def get_response(response_id: str, request: Request) -> Response:
        return await pinned_call(request, "GET", response_id, "")

    @router.delete("/v1/responses/{response_id}")
    async def delete_response(response_id: str, request: Request) -> Response:
        return await pinned_call(request, "DELETE", response_id, "")

    @router.post("/v1/responses/{response_id}/cancel")
    async def cancel_response(response_id: str, request: Request) -> Response:
        return await pinned_call(request, "POST", response_id, "/cancel")

    @router.get("/v1/responses/{response_id}/input_items")
    async def response_input_items(response_id: str, request: Request) -> Response:
        return await pinned_call(request, "GET", response_id, "/input_items")

    @router.post("/v1/images/generations")
    async def image_generations(request: Request) -> Response:
        return await handle(request, "/images/generations", "image")

    @router.post("/v1/audio/speech")
    async def speech(request: Request) -> Response:
        return await handle(request, "/audio/speech", "speech")

    # ----------------------------------------------------- Ollama's native client API

    @router.post("/api/chat")
    async def ollama_chat(request: Request) -> Response:
        return await handle(request, "/api/chat", "chat")

    @router.post("/api/generate")
    async def ollama_generate(request: Request) -> Response:
        return await handle(request, "/api/generate", "chat")

    @router.post("/api/embed")
    async def ollama_embed(request: Request) -> Response:
        return await handle(request, "/api/embed", "embedding")

    @router.post("/api/embeddings")
    async def ollama_embeddings(request: Request) -> Response:
        return await handle(request, "/api/embeddings", "embedding")

    def ollama_model(group: ModelGroup) -> dict[str, Any]:
        details = {
            "parent_model": "",
            "format": "",
            "family": "",
            "families": None,
            "parameter_size": "",
            "quantization_level": "",
        }
        return {
            "name": group.name,
            "model": group.name,
            "modified_at": "1970-01-01T00:00:00Z",
            "size": 0,
            "digest": "",
            "details": details,
        }

    @router.get("/api/tags")
    async def ollama_tags(request: Request) -> JSONResponse:
        _, principal = begin(request)
        models = [
            ollama_model(g)
            for g in runtime.groups.values()
            if principal.allows(g.name)
            and (g.kind is None or "chat" in g.kind or "embedding" in g.kind)
        ]
        return JSONResponse({"models": models})

    @router.post("/api/show")
    async def ollama_show(request: Request) -> JSONResponse:
        _, principal = begin(request)
        body = await read_json(request)
        model = body.get("model", body.get("name"))
        if not isinstance(model, str) or not model:
            raise ProxyError(400, "Missing required field 'model'.", code="missing_model")
        group = _group_for(runtime, principal, ollama_name(runtime, "/api/show", model))
        check_size(group, getattr(request.state, "body_size", 0))
        kinds = group.kind or ["chat"]
        capabilities = [
            c for k, c in (("chat", "completion"), ("embedding", "embedding")) if k in kinds
        ]
        window = runtime.group_context(group)
        reported = runtime.group_capabilities(group)
        capabilities += [c for c in reported["capabilities"] if c not in capabilities]
        return JSONResponse(
            {
                "modelfile": "",
                "parameters": f"num_ctx {window}" if window else "",
                "template": "",
                "details": ollama_model(group)["details"],
                # clients read "<architecture>.context_length" (or any key ending that way)
                "model_info": (
                    {"general.architecture": "attorouter", "attorouter.context_length": window}
                    if window
                    else {}
                ),
                "capabilities": capabilities,
                "capabilities_guaranteed": reported["guaranteed"],
            }
        )

    @router.get("/api/ps")
    async def ollama_ps(request: Request) -> JSONResponse:
        begin(request)
        return JSONResponse({"models": []})  # what is loaded is the upstreams' business

    @router.get("/api/version")
    async def ollama_version(request: Request) -> JSONResponse:
        begin(request)
        return JSONResponse({"version": OLLAMA_COMPAT_VERSION})

    def model_object(group: ModelGroup, anthropic: bool = False) -> dict[str, Any]:
        """A model group as a client's model listing wants it, with its context window under
        every name clients look for (only when it is known: see ``Runtime.group_context``)."""
        window = runtime.group_context(group)
        reported = runtime.group_capabilities(group)
        said = bool(reported["capabilities"] or reported["unsupported"])  # else: nothing known
        if anthropic:
            found = {"type": "model", "id": group.name, "display_name": group.name}
            found["created_at"] = "1970-01-01T00:00:00Z"
            reserved = runtime.config.routers[group.router].context_check.default_output
            input_max = runtime.group_input(group, reserved)
            if input_max:
                found["max_input_tokens"] = input_max
            support = {
                field: {"supported": cap in reported["capabilities"]}
                for field, cap in (("image_input", "vision"), ("thinking", "thinking"))
                if cap in reported["capabilities"] or cap in reported["unsupported"]
            }
            if support:
                found["capabilities"] = support
            return found
        found = {"id": group.name, "object": "model", "created": 0, "owned_by": "attorouter"}
        if said:
            # the superset: a request that needs one goes to a member that has it
            found["capabilities"] = reported["capabilities"]
            found["capabilities_guaranteed"] = reported["guaranteed"]
        if window:  # OpenRouter / Unsloth, LM Studio and vLLM spell it differently
            found |= {"context_length": window, "max_context_length": window}
            found["max_model_len"] = window
        return found

    @router.get("/v1/models")
    async def list_models(request: Request) -> JSONResponse:
        _, principal = begin(request)
        anthropic = "anthropic-version" in request.headers
        groups = [g for g in runtime.groups.values() if principal.allows(g.name)]
        names = [g.name for g in groups]
        data = [model_object(g, anthropic) for g in groups]
        if anthropic:
            return JSONResponse(
                {
                    "data": data,
                    "has_more": False,
                    "first_id": names[0] if names else None,
                    "last_id": names[-1] if names else None,
                }
            )
        return JSONResponse({"object": "list", "data": data})

    @router.get("/v1/models/{model_id:path}")
    async def get_model(model_id: str, request: Request) -> JSONResponse:
        _, principal = begin(request)
        group = _group_for(runtime, principal, model_id)
        return JSONResponse(model_object(group, "anthropic-version" in request.headers))

    return router
