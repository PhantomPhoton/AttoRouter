import asyncio

import httpx
import pytest

from attorouter.config import parse_config
from attorouter.service import create_service_app

from .support import fake_upstream, free_port, serve_app

KEYS = """
keys:
  - { name: kitchen, key: kitchen-secret-123456, priority: 100 }
  - { name: batch, key: batch-secret-1234567, priority: 1, models: [fast] }
  - { name: off, key: off-secret-12345678901, enabled: false }
"""


def make_config(upstream_url: str, *, extra: str = "", keys: str = KEYS, up_extra: str = "") -> str:
    return f"""
upstreams:
  - name: gpu
    type: ollama
    base_url: "{upstream_url}"
    max_concurrent: 1
    health: {{ probe: none }}
    {up_extra}
  - name: rig
    type: openai
    base_url: "{upstream_url}/v1"
    api_key: upstream-secret
    max_concurrent: 2
    health: {{ probe: none }}
routers:
  r:
    queue: {{ max_wait: 300ms }}
    tiers:
      - upstreams: [gpu]
      - upstreams: [rig]
models:
  - name: fast
    router: r
    members:
      - {{ upstream: gpu, model: "llama3.1:8b" }}
      - {{ upstream: rig, model: "gpt-fast" }}
  - name: boom-500
    router: r
    members: [gpu]
  - name: hang
    router: r
    members: [gpu]
  - name: slow-stream
    router: r
    members: [gpu]
  - name: midstream-die
    router: r
    members: [gpu]
  - name: embedder
    router: r
    kind: embedding
    members: [gpu]
{extra}
{keys}
"""


class Env:
    def __init__(self, upstream, client, runtime):
        self.upstream = upstream
        self.client = client
        self.runtime = runtime


@pytest.fixture
async def env():
    async with fake_upstream() as upstream:
        loaded = parse_config(make_config(upstream.url))
        app = create_service_app(loaded)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://svc") as client:
            yield Env(upstream, client, app.state.runtime)
        await app.state.runtime.aclose()


AUTH = {"authorization": "Bearer kitchen-secret-123456"}


def chat(model="fast", **extra):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], **extra}


# ------------------------------------------------------------------ auth


async def test_missing_and_invalid_keys_get_openai_shaped_401(env):
    r = await env.client.post("/v1/chat/completions", json=chat())
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    assert r.json()["error"]["code"] == "missing_api_key"
    assert r.json()["error"]["type"] == "authentication_error"
    assert r.headers["x-attorouter-request-id"].startswith("req_")

    r = await env.client.post(
        "/v1/chat/completions", json=chat(), headers={"authorization": "Bearer nope"}
    )
    assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_api_key"
    assert env.upstream.requests == []


async def test_disabled_key_is_rejected_like_an_invalid_one(env):
    headers = {"authorization": "Bearer off-secret-12345678901"}
    r = await env.client.post("/v1/chat/completions", json=chat(), headers=headers)
    assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_api_key"


async def test_x_api_key_header_is_accepted(env):
    r = await env.client.post(
        "/v1/chat/completions", json=chat(), headers={"x-api-key": "kitchen-secret-123456"}
    )
    assert r.status_code == 200


async def test_sha256_stored_keys_work(env):
    from attorouter.security import hash_key

    keys = f"keys:\n  - {{ name: hashed, key: '{hash_key('plain-secret-abcdef')}' }}\n"
    loaded = parse_config(make_config(env.upstream.url, keys=keys))
    app = create_service_app(loaded)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://s") as c:
        ok = await c.post(
            "/v1/chat/completions",
            json=chat(),
            headers={"authorization": "Bearer plain-secret-abcdef"},
        )
        bad = await c.post(
            "/v1/chat/completions", json=chat(), headers={"authorization": "Bearer other"}
        )
    assert ok.status_code == 200 and bad.status_code == 401
    await app.state.runtime.aclose()


async def test_no_keys_configured_means_every_request_is_refused(env):
    loaded = parse_config(make_config(env.upstream.url, keys=""))
    app = create_service_app(loaded)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://s") as c:
        for call in (
            c.post("/v1/chat/completions", json=chat()),
            c.post("/v1/chat/completions", json=chat(), headers=AUTH),
            c.get("/v1/models"),
        ):
            r = await call
            assert r.status_code == 401
            assert r.json()["error"]["code"] == "no_access_keys"
        assert (await c.get("/healthz")).status_code == 200  # liveness needs no key
    await app.state.runtime.aclose()


async def test_an_empty_key_is_open_access_and_a_real_key_still_wins(env):
    keys = (
        "keys:\n"
        '  - { name: open, key: "", priority: 3, models: [fast] }\n'
        "  - { name: real, key: real-secret-1234567, priority: 50 }\n"
        "  - { name: off, key: disabled-secret-12345, enabled: false }\n"
    )
    app = create_service_app(parse_config(make_config(env.upstream.url, keys=keys)))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://s") as c:
        # no key, or any token an SDK insists on sending, is the open key
        anon = await c.post("/v1/chat/completions", json=chat())
        assert anon.status_code == 200
        sdk = await c.post(
            "/v1/chat/completions", json=chat(), headers={"authorization": "Bearer sk-anything"}
        )
        assert sdk.status_code == 200
        assert (await c.get("/v1/models")).status_code == 200
        # its own settings apply: only the models it lists
        other = await c.post("/v1/chat/completions", json=chat(model="embedder"))
        assert other.status_code in (403, 404)
        # a real key is matched first and is not downgraded to the open one
        real = await c.post(
            "/v1/chat/completions",
            json=chat(),
            headers={"authorization": "Bearer real-secret-1234567"},
        )
        assert real.status_code == 200
        # a disabled key stays refused, it does not fall through to the open key
        off = await c.post(
            "/v1/chat/completions",
            json=chat(),
            headers={"authorization": "Bearer disabled-secret-12345"},
        )
        assert off.status_code == 401
    await app.state.runtime.aclose()


# ---------------------------------------------------------------- models


async def test_models_listing_is_filtered_per_key(env):
    r = await env.client.get("/v1/models", headers=AUTH)
    ids = [m["id"] for m in r.json()["data"]]
    assert r.json()["object"] == "list"
    assert {"fast", "boom-500", "embedder"} <= set(ids)

    r = await env.client.get("/v1/models", headers={"authorization": "Bearer batch-secret-1234567"})
    assert [m["id"] for m in r.json()["data"]] == ["fast"]


async def test_get_single_model_and_hidden_models_look_nonexistent(env):
    r = await env.client.get("/v1/models/fast", headers=AUTH)
    assert r.json()["id"] == "fast"
    batch = {"authorization": "Bearer batch-secret-1234567"}
    hidden = await env.client.get("/v1/models/embedder", headers=batch)
    missing = await env.client.get("/v1/models/nonexistent", headers=batch)
    assert hidden.status_code == missing.status_code == 404
    assert hidden.json()["error"]["code"] == "model_not_found"


async def test_key_cannot_use_models_it_is_not_allowed(env):
    batch = {"authorization": "Bearer batch-secret-1234567"}
    r = await env.client.post("/v1/chat/completions", json=chat("embedder"), headers=batch)
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"
    assert env.upstream.requests == []


# ----------------------------------------------------------- request path


async def test_chat_rewrites_model_forwards_unknown_fields_and_hides_client_key(env):
    r = await env.client.post(
        "/v1/chat/completions",
        json=chat(temperature=0, some_new_provider_field={"a": 1}),
        headers=AUTH,
    )
    assert r.status_code == 200
    sent = env.upstream.last
    assert sent["path"] == "/v1/chat/completions"
    assert sent["body"]["model"] == "llama3.1:8b"  # group name rewritten to the member's model
    assert sent["body"]["some_new_provider_field"] == {"a": 1}
    assert sent["body"]["temperature"] == 0
    assert "kitchen-secret" not in str(sent["headers"])  # the client's key never leaves
    assert "authorization" not in sent["headers"]  # gpu has no api_key
    assert r.json()["model"] == "llama3.1:8b"
    assert r.headers["x-attorouter-upstream"] == "gpu"
    assert r.headers["x-attorouter-request-id"].startswith("req_")


async def test_upstream_api_key_is_sent_as_bearer(env):
    # Pause the first tier so the request lands on 'rig', which has an api_key.
    loaded = parse_config(make_config(env.upstream.url, up_extra="paused: true"))
    app = create_service_app(loaded)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://s") as c:
        r = await c.post("/v1/chat/completions", json=chat(), headers=AUTH)
    assert r.headers["x-attorouter-upstream"] == "rig"
    assert env.upstream.last["headers"]["authorization"] == "Bearer upstream-secret"
    assert env.upstream.last["body"]["model"] == "gpt-fast"
    await app.state.runtime.aclose()


async def test_completions_and_embeddings_routes(env):
    r = await env.client.post(
        "/v1/completions", json={"model": "fast", "prompt": "x"}, headers=AUTH
    )
    assert r.json()["model"] == "llama3.1:8b" and env.upstream.last["path"] == "/v1/completions"
    r = await env.client.post(
        "/v1/embeddings", json={"model": "embedder", "input": "x"}, headers=AUTH
    )
    assert r.status_code == 200 and env.upstream.last["path"] == "/v1/embeddings"


async def test_kind_mismatch_is_a_clean_400(env):
    r = await env.client.post("/v1/chat/completions", json=chat("embedder"), headers=AUTH)
    assert r.status_code == 400 and r.json()["error"]["code"] == "model_kind_mismatch"
    assert env.upstream.requests == []


async def test_request_validation_errors(env):
    cases = [
        ({"content": b"{not json"}, "invalid_json"),
        ({"content": b"[1, 2]"}, "invalid_json"),
        ({"json": {"messages": []}}, "missing_model"),
        ({"json": {"model": ""}}, "missing_model"),
        ({"json": {"model": 5}}, "missing_model"),
    ]
    for kwargs, code in cases:
        r = await env.client.post("/v1/chat/completions", headers=AUTH, **kwargs)
        assert r.status_code == 400 and r.json()["error"]["code"] == code, kwargs
    r = await env.client.post("/v1/chat/completions", json=chat("ghost"), headers=AUTH)
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"


async def test_unknown_routes_use_the_openai_error_shape(env):
    r = await env.client.get("/v1/nope", headers=AUTH)
    assert r.status_code == 404 and "error" in r.json()


# --------------------------------------------------------------- routing


async def test_paused_upstreams_are_skipped_and_all_paused_is_503(env):
    loaded = parse_config(make_config(env.upstream.url, up_extra="paused: true"))
    app = create_service_app(loaded)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://s") as c:
        # 'boom-500' only has a member on the paused 'gpu'
        r = await c.post("/v1/chat/completions", json=chat("boom-500"), headers=AUTH)
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "no_available_upstream"
    assert r.headers["retry-after"] == "5"
    await app.state.runtime.aclose()


async def test_first_tier_wins_when_available(env):
    r = await env.client.post("/v1/chat/completions", json=chat(), headers=AUTH)
    assert r.headers["x-attorouter-upstream"] == "gpu"


# ---------------------------------------------------------- upstream errors


async def test_upstream_error_status_and_body_pass_through(env):
    r = await env.client.post("/v1/chat/completions", json=chat("boom-500"), headers=AUTH)
    assert r.status_code == 500 and r.json()["error"]["message"] == "kaboom"
    text = env.runtime.metrics.render()
    failures = (
        'attorouter_upstream_failures_total{model="boom-500",reason="http_5xx",upstream="gpu"}'
    )
    assert f"{failures} 1" in text
    assert 'outcome="failed"' in text and 'model="boom-500"' in text


async def test_unreachable_upstream_is_502():
    loaded = parse_config(make_config(f"http://127.0.0.1:{free_port()}"))
    app = create_service_app(loaded)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://s") as c:
        r = await c.post("/v1/chat/completions", json=chat(), headers=AUTH)
    assert r.status_code == 502 and r.json()["error"]["code"] == "upstream_unreachable"
    text = app.state.runtime.metrics.render()
    assert 'attorouter_upstream_failures_total{model="fast",reason="unreachable",upstream=' in text
    # giving up on every member is a failed request too, not just a failed attempt
    assert 'attorouter_requests_total{key="kitchen",model="fast",outcome="failed",router=' in text
    await app.state.runtime.aclose()


async def test_first_byte_timeout_is_504(env):
    loaded = parse_config(make_config(env.upstream.url, up_extra="timeout: { first_byte: 300ms }"))
    app = create_service_app(loaded)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://s") as c:
        r = await c.post("/v1/chat/completions", json=chat("hang"), headers=AUTH)
    assert r.status_code == 504 and r.json()["error"]["code"] == "upstream_timeout"
    await app.state.runtime.aclose()


# ---------------------------------------------------------------- streaming


async def test_streaming_passthrough(env):
    async with env.client.stream(
        "POST", "/v1/chat/completions", json=chat(stream=True), headers=AUTH
    ) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        text = "".join([part async for part in r.aiter_text()])
    events = [line for line in text.split("\n\n") if line]
    assert events[0].startswith('data: {"n": 0')
    assert events[-1] == "data: [DONE]"
    # 3 chunks + the finish chunk + [DONE]; the usage-only chunk AttoRouter asked the upstream
    # for (stream_options.include_usage) was removed again because this client didn't ask for it
    assert len(events) == 5
    assert not any('"usage"' in e for e in events)


async def test_midstream_upstream_failure_ends_the_sse_stream_with_an_error_event(env):
    async with env.client.stream(
        "POST", "/v1/chat/completions", json=chat("midstream-die", stream=True), headers=AUTH
    ) as r:
        text = "".join([part async for part in r.aiter_text()])
    assert 'data: {"n": 0}' in text and 'data: {"n": 1}' in text
    assert '"code": "upstream_error"' in text


async def test_idle_timeout_ends_a_stalled_stream(env):
    # 'slow-stream' emits every 50ms, so a 10ms idle timeout trips between chunks.
    loaded = parse_config(make_config(env.upstream.url, up_extra="timeout: { idle: 10ms }"))
    app = create_service_app(loaded)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://s") as c:
        body = chat("slow-stream", stream=True)
        async with c.stream("POST", "/v1/chat/completions", json=body, headers=AUTH) as r:
            text = "".join([part async for part in r.aiter_text()])
    assert '"code": "upstream_timeout"' in text
    await app.state.runtime.aclose()


async def test_client_disconnect_cancels_the_upstream_request():
    """Dropping the client connection must close the upstream request (it would otherwise keep
    generating tokens on a GPU nobody is listening to)."""
    async with fake_upstream() as upstream:
        app = create_service_app(parse_config(make_config(upstream.url)))
        svc_port = free_port()
        async with serve_app(app, svc_port):
            async with (
                httpx.AsyncClient(timeout=5) as client,
                client.stream(
                    "POST",
                    f"http://127.0.0.1:{svc_port}/v1/chat/completions",
                    json=chat("slow-stream", stream=True),
                    headers=AUTH,
                ) as r,
            ):
                first = await anext(r.aiter_bytes())
                assert first.startswith(b"data:")
                assert not upstream.stream_cancelled.is_set()
                # leaving the block closes the client connection mid-stream
            await asyncio.wait_for(upstream.stream_cancelled.wait(), timeout=5)
