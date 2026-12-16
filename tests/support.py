"""Test helpers: a controllable fake upstream served by a real uvicorn server."""

from __future__ import annotations

import asyncio
import json
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from ruamel.yaml import YAML

#: an open access key, for tests that don't care about authentication
OPEN_KEY = 'keys:\n  - { name: anonymous, key: "" }\n'


def write_config(directory: Path, text: str) -> Path:
    """Split a YAML document holding every section into the per-section files the loader
    reads (``upstreams.yaml``, ``keys.yaml``, ...) and return the directory."""
    yaml = YAML(typ="rt")
    yaml.width = 4096
    directory.mkdir(parents=True, exist_ok=True)
    for section, value in yaml.load(text).items():
        out = StringIO()
        yaml.dump({section: value}, out)
        (directory / f"{section}.yaml").write_text(out.getvalue())
    return directory


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class FakeUpstream:
    port: int
    requests: list[dict[str, Any]] = field(default_factory=list)
    stream_cancelled: asyncio.Event = field(default_factory=asyncio.Event)
    stream_started: asyncio.Event = field(default_factory=asyncio.Event)
    probe_status: int = 200  # what the health endpoints answer; tests flip it
    probes: list[str] = field(default_factory=list)
    response_count: int = 0  # ids handed out by /v1/responses
    loaded: list[str] = field(default_factory=list)  # what GET /api/ps reports
    ps_status: int = 200
    n_ctx: int | None = None  # what GET /props reports as the context window (None: no /props)
    props_status: int = 200
    models_listing: dict[str, Any] | None = None  # what GET /v1/models reports (None: empty)
    props_extra: dict[str, Any] = field(default_factory=dict)  # more fields in the /props reply
    ps_windows: dict[str, int] = field(default_factory=dict)  # model -> context_length in /api/ps
    show_caps: dict[str, list[str]] = field(default_factory=dict)  # Ollama /api/show per model
    anthropic_models: dict[str, dict[str, Any]] = field(default_factory=dict)  # /v1/models/{id}
    release: asyncio.Event = field(default_factory=asyncio.Event)  # unblocks 'hang' at teardown

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def last(self) -> dict[str, Any]:
        return self.requests[-1]


def make_fake_app(state: FakeUpstream) -> FastAPI:
    app = FastAPI()

    async def record(request: Request) -> dict[str, Any]:
        body = await request.json()
        state.requests.append(
            {"path": request.url.path, "headers": dict(request.headers), "body": body}
        )
        return body  # type: ignore[no-any-return]

    @app.post("/v1/chat/completions")
    async def chat(request: Request):  # type: ignore[no-untyped-def]
        body = await record(request)
        model = body.get("model", "")

        if model == "boom-500":
            return JSONResponse({"error": {"message": "kaboom", "type": "server_error"}}, 500)
        if model == "boom-400":
            return JSONResponse(
                {"error": {"message": "nope", "type": "invalid_request_error"}}, 400
            )
        if model == "hang":
            await state.release.wait()
        if model == "tool-call":
            call = {"id": "call_1", "type": "function"}
            if body.get("stream"):

                async def tool_events() -> AsyncIterator[bytes]:
                    parts = ['{"city":', '"Paris"}']
                    for i, part in enumerate(parts):
                        function: dict[str, Any] = {"arguments": part}
                        if i == 0:
                            function["name"] = "weather"
                        delta = {
                            "tool_calls": [
                                {"index": 0, **(call if i == 0 else {}), "function": function}
                            ]
                        }
                        yield f"data: {json.dumps({'choices': [{'delta': delta}]})}\n\n".encode()
                    stop = {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}
                    yield f"data: {json.dumps(stop)}\n\n".encode()
                    usage = {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 6}}
                    yield f"data: {json.dumps(usage)}\n\n".encode()
                    yield b"data: [DONE]\n\n"

                return StreamingResponse(tool_events(), media_type="text/event-stream")
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        **call,
                        "function": {"name": "weather", "arguments": '{"city":"Paris"}'},
                    }
                ],
            }
            return JSONResponse(
                {
                    "model": model,
                    "choices": [{"message": message, "finish_reason": "tool_calls"}],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 6},
                }
            )
        if body.get("stream"):

            async def events() -> AsyncIterator[bytes]:
                state.stream_started.set()
                try:
                    if model == "midstream-die":
                        yield b'data: {"n": 0}\n\n'
                        yield b'data: {"n": 1}\n\n'
                        raise RuntimeError("upstream died")
                    if model == "role-first":  # a role-only event, then a wait, then the text
                        role = {"choices": [{"delta": {"role": "assistant", "content": ""}}]}
                        yield f"data: {json.dumps(role)}\n\n".encode()
                        await asyncio.sleep(0.3)
                    if model == "slow-stream":
                        count, pace = 1000, 0.05
                    elif model == "paced-stream":
                        count, pace = 8, 0.05
                    else:
                        count, pace = 3, 0
                    for i in range(count):
                        chunk = {
                            "n": i,
                            "model": model,
                            "choices": [{"delta": {"content": "tok "}, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n".encode()
                        if pace:
                            await asyncio.sleep(pace)
                    stop = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
                    yield f"data: {json.dumps(stop)}\n\n".encode()
                    options = body.get("stream_options") or {}
                    if options.get("include_usage") and model != "no-usage":
                        usage = {
                            "choices": [],
                            "usage": {
                                "prompt_tokens": 11,
                                "completion_tokens": 3,
                                "prompt_tokens_details": {"cached_tokens": 5},
                            },
                        }
                        yield f"data: {json.dumps(usage)}\n\n".encode()
                    yield b"data: [DONE]\n\n"
                except asyncio.CancelledError:
                    state.stream_cancelled.set()
                    raise

            return StreamingResponse(events(), media_type="text/event-stream")
        reply = {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "model": model,
            "choices": [
                {
                    "message": {"role": "assistant", "content": "hello there"},
                    "finish_reason": "stop",
                }
            ],
        }
        if model != "no-usage":
            reply["usage"] = {"prompt_tokens": 7, "completion_tokens": 2}
        return JSONResponse(reply)

    @app.post("/v1/completions")
    async def completions(request: Request) -> dict[str, Any]:
        body = await record(request)
        return {"object": "text_completion", "model": body.get("model")}

    @app.post("/v1/embeddings")
    async def embeddings(request: Request) -> dict[str, Any]:
        body = await record(request)
        inputs = body.get("input")
        count = len(inputs) if isinstance(inputs, list) else 1
        return {
            "object": "list",
            "model": body.get("model"),
            "data": [
                {"object": "embedding", "index": i, "embedding": [0.1 * (i + 1), 0.2]}
                for i in range(count)
            ],
            "usage": {"prompt_tokens": 5, "total_tokens": 5},
        }

    @app.post("/v1/images/generations")
    async def images(request: Request) -> dict[str, Any]:
        await record(request)
        return {
            "created": 1,
            "data": [{"b64_json": "QUJD" * 1000}],
            "usage": {"input_tokens": 12, "output_tokens": 1056, "total_tokens": 1068},
        }

    @app.post("/v1/responses")
    async def create_response(request: Request):  # type: ignore[no-untyped-def]
        body = await record(request)
        state.response_count += 1
        rid = f"resp_{state.port}_{state.response_count}"
        usage = {
            "input_tokens": 21,
            "output_tokens": 4,
            "total_tokens": 25,
            "input_tokens_details": {"cached_tokens": 8},
        }
        done = {"id": rid, "object": "response", "status": "completed", "usage": usage}
        if body.get("stream"):

            async def events() -> AsyncIterator[bytes]:
                def event(kind: str, data: dict[str, Any]) -> bytes:
                    payload = json.dumps({"type": kind, **data})
                    return f"event: {kind}\ndata: {payload}\n\n".encode()

                yield event("response.created", {"response": {"id": rid, "status": "in_progress"}})
                for word in ("hel", "lo"):
                    yield event("response.output_text.delta", {"delta": word})
                yield event("response.completed", {"response": done})

            return StreamingResponse(events(), media_type="text/event-stream")
        message = {"type": "message", "content": [{"type": "output_text", "text": "hello"}]}
        return JSONResponse({**done, "model": body.get("model"), "output": [message]})

    @app.get("/v1/responses/{rid}")
    async def get_response(rid: str, request: Request) -> dict[str, Any]:
        state.requests.append({"path": request.url.path, "query": request.url.query, "body": None})
        return {"id": rid, "object": "response"}

    @app.delete("/v1/responses/{rid}")
    async def delete_response(rid: str, request: Request) -> dict[str, Any]:
        state.requests.append({"path": request.url.path, "query": "", "body": None})
        return {"id": rid, "deleted": True}

    @app.post("/v1/responses/{rid}/cancel")
    async def cancel_response(rid: str, request: Request) -> dict[str, Any]:
        state.requests.append({"path": request.url.path, "query": "", "body": None})
        return {"id": rid, "status": "cancelled"}

    @app.get("/v1/responses/{rid}/input_items")
    async def response_items(rid: str, request: Request) -> dict[str, Any]:
        state.requests.append({"path": request.url.path, "query": "", "body": None})
        return {"object": "list", "data": []}

    @app.post("/v1/rerank")
    async def rerank(request: Request) -> dict[str, Any]:
        await record(request)
        return {
            "results": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}],
            "usage": {"total_tokens": 9},
        }

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(request: Request) -> dict[str, Any]:
        raw = await request.body()
        state.requests.append(
            {"path": request.url.path, "headers": dict(request.headers), "body": raw}
        )
        return {"text": "hello world"}

    @app.post("/v1/audio/speech")
    async def speech(request: Request) -> Response:
        await record(request)
        return Response(b"RIFF....fakeaudio", media_type="audio/wav")

    @app.post("/api/chat")
    async def ollama_chat(request: Request):  # type: ignore[no-untyped-def]
        body = await record(request)
        model = body.get("model", "")
        if model == "boom-500":
            return JSONResponse({"error": "kaboom"}, 500)
        if model == "boom-400":
            return JSONResponse({"error": "nope"}, 400)
        final = {
            "model": model,
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 13,
            "eval_count": 4,
        }
        if body.get("stream") is False:
            return JSONResponse(
                {**final, "message": {"role": "assistant", "content": "hello there"}}
            )

        async def lines() -> AsyncIterator[bytes]:
            for word in ("hello ", "there"):
                piece = {"model": model, "done": False, "message": {"content": word}}
                yield json.dumps(piece).encode() + b"\n"
            yield json.dumps({**final, "message": {"role": "assistant", "content": ""}}).encode()
            yield b"\n"

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    @app.post("/api/generate")
    async def ollama_generate(request: Request) -> dict[str, Any]:
        body = await record(request)
        return {
            "model": body.get("model"),
            "response": "generated",
            "done": True,
            "prompt_eval_count": 3,
            "eval_count": 1,
        }

    @app.post("/api/embed")
    async def ollama_embed(request: Request) -> dict[str, Any]:
        body = await record(request)
        return {"model": body.get("model"), "embeddings": [[0.5, 0.5]], "prompt_eval_count": 2}

    @app.post("/v1/messages")
    async def messages(request: Request):  # type: ignore[no-untyped-def]
        body = await record(request)
        model = body.get("model", "")
        if model == "overloaded":
            err = {"type": "overloaded_error", "message": "Overloaded"}
            return JSONResponse({"type": "error", "error": err}, 529)
        if model == "rate-limited":
            err = {"type": "rate_limit_error", "message": "slow down"}
            return JSONResponse({"type": "error", "error": err}, 429)
        usage = {
            "input_tokens": 10,
            "cache_read_input_tokens": 4,
            "cache_creation_input_tokens": 2,
            "output_tokens": 5,
        }
        tool = model == "tool-call"
        if not body.get("stream"):
            content: list[dict[str, Any]] = (
                [{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "x"}}]
                if tool
                else [{"type": "text", "text": "hello there"}]
            )
            return JSONResponse(
                {
                    "id": "msg_01",
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": content,
                    "stop_reason": "tool_use" if tool else "end_turn",
                    "usage": usage,
                }
            )

        def event(name: str, data: dict[str, Any]) -> bytes:
            return f"event: {name}\ndata: {json.dumps(data)}\n\n".encode()

        async def events() -> AsyncIterator[bytes]:
            start = {"id": "msg_01", "model": model, "usage": {**usage, "output_tokens": 1}}
            yield event("message_start", {"type": "message_start", "message": start})
            yield event("ping", {"type": "ping"})
            if tool:
                block = {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}
                yield event(
                    "content_block_start",
                    {"type": "content_block_start", "index": 0, "content_block": block},
                )
                for part in ('{"q":', ' "x"}'):
                    delta = {"type": "input_json_delta", "partial_json": part}
                    yield event(
                        "content_block_delta",
                        {"type": "content_block_delta", "index": 0, "delta": delta},
                    )
            else:
                block = {"type": "text", "text": ""}
                yield event(
                    "content_block_start",
                    {"type": "content_block_start", "index": 0, "content_block": block},
                )
                for part in ("Hel", "lo"):
                    delta = {"type": "text_delta", "text": part}
                    yield event(
                        "content_block_delta",
                        {"type": "content_block_delta", "index": 0, "delta": delta},
                    )
            yield event("content_block_stop", {"type": "content_block_stop", "index": 0})
            yield event(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "tool_use" if tool else "end_turn"},
                    "usage": {"output_tokens": 5},
                },
            )
            yield event("message_stop", {"type": "message_stop"})

        return StreamingResponse(events(), media_type="text/event-stream")

    async def probe(request: Request) -> JSONResponse:
        state.probes.append(request.url.path)
        return JSONResponse({"data": [], "models": []}, status_code=state.probe_status)

    @app.get("/api/ps")
    async def ps() -> JSONResponse:
        models = [
            {
                "name": m,
                "model": m,
                **({"context_length": state.ps_windows[m]} if m in state.ps_windows else {}),
            }
            for m in state.loaded
        ]
        return JSONResponse({"models": models}, status_code=state.ps_status)

    @app.get("/props")
    async def props() -> JSONResponse:
        if state.n_ctx is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        body = {
            "default_generation_settings": {"n_ctx": state.n_ctx},
            "total_slots": 1,
            **state.props_extra,
        }
        return JSONResponse(body, status_code=state.props_status)

    app.add_api_route("/api/tags", probe, methods=["GET"])

    @app.post("/api/show")
    async def show(request: Request) -> JSONResponse:
        model = (await request.json()).get("model")
        if model not in state.show_caps:
            return JSONResponse({"error": "model not found"}, status_code=404)
        return JSONResponse({"capabilities": state.show_caps[model]})

    @app.get("/v1/models/{model_id:path}")
    async def model_info(model_id: str) -> JSONResponse:
        if model_id not in state.anthropic_models:
            return JSONResponse({"error": "not found"}, status_code=404)
        return JSONResponse(state.anthropic_models[model_id])

    @app.get("/v1/models")
    async def models_list(request: Request) -> JSONResponse:
        if state.models_listing is None:
            return await probe(request)
        state.probes.append(request.url.path)
        return JSONResponse(state.models_listing, status_code=state.probe_status)

    return app


@asynccontextmanager
async def serve_app(app: Any, port: int) -> AsyncIterator[uvicorn.Server]:
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)
    )
    task = asyncio.create_task(server.serve())
    for _ in range(200):
        if server.started:
            break
        await asyncio.sleep(0.02)
    else:  # pragma: no cover
        raise RuntimeError("server did not start")
    try:
        yield server
    finally:
        server.should_exit = True
        await task


@asynccontextmanager
async def fake_upstream() -> AsyncIterator[FakeUpstream]:
    state = FakeUpstream(port=free_port())
    async with serve_app(make_fake_app(state), state.port):
        try:
            yield state
        finally:
            state.release.set()
