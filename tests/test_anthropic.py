import json

import httpx
import pytest

from attorouter.config import parse_config
from attorouter.service import create_service_app

from .support import fake_upstream

AUTH = {"authorization": "Bearer kitchen-secret-123456"}
X_AUTH = {"x-api-key": "kitchen-secret-123456", "anthropic-version": "2023-06-01"}


def config(url: str, *, router_extra: str = "") -> str:
    return f"""
upstreams:
  - name: claude
    type: anthropic
    base_url: "{url}"
    api_key: ant-secret
    anthropic_beta: [beta-a]
    max_concurrent: 2
    health: {{ probe: none }}
  - name: local
    type: openai
    base_url: "{url}/v1"
    max_concurrent: 2
    health: {{ probe: none }}
  - name: local2
    type: openai
    base_url: "{url}/v1"
    max_concurrent: 2
    health: {{ probe: none }}
routers:
  r:
    prompt_cache: {{ enabled: true }}
    tiers: [ {{ upstreams: [claude, local, local2], select: round_robin }} ]
    {router_extra}
  anth:
    prompt_cache: {{ enabled: true }}
    tiers: [ {{ upstreams: [claude] }} ]
  loc:
    tiers: [ {{ upstreams: [local] }} ]
  two:
    session_affinity: {{ enabled: true, busy_wait: 200ms }}
    tiers: [ {{ upstreams: [local, local2], select: round_robin }} ]
  retrying:
    retry: {{ attempts: 1 }}
    tiers: [ {{ upstreams: [claude] }}, {{ upstreams: [local] }} ]
keys:
  - {{ name: kitchen, key: kitchen-secret-123456, priority: 100 }}
models:
  - {{ name: sonnet, router: anth, members: [ {{ upstream: claude, model: claude-real }} ] }}
  - {{ name: tooler, router: anth, members: [ {{ upstream: claude, model: tool-call }} ] }}
  - {{ name: llama, router: loc, members: [ {{ upstream: local, model: llama-real }} ] }}
  - {{ name: pair, router: two, members: [local, local2] }}
  - {{ name: flaky, router: retrying, members: [ {{ upstream: claude, model: overloaded }}, {{ upstream: local, model: ok }} ] }}
  - {{ name: limited, router: anth, members: [ {{ upstream: claude, model: rate-limited }} ] }}
"""


@pytest.fixture
async def env():
    async with fake_upstream() as fake:
        app = create_service_app(parse_config(config(fake.url)))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://s"
        ) as client:
            env = type("Env", (), {})()
            env.fake, env.client, env.app = fake, client, app
            yield env
        await app.state.runtime.aclose()


def chat(model="sonnet", **extra):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], **extra}


def messages(model="sonnet", **extra):
    return {
        "model": model,
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hi"}],
        **extra,
    }


async def collect(client, path, body, headers):
    async with client.stream("POST", path, json=body, headers=headers) as r:
        text = "".join([part async for part in r.aiter_text()])
        return r, text


def events(text):
    out = []
    for block in text.split("\n\n"):
        if block.strip():
            payload = block.split("data: ", 1)[1]
            out.append(payload if payload == "[DONE]" else json.loads(payload))
    return out


def total(node, key):
    if isinstance(node, dict):
        return sum(v if k == key and isinstance(v, int) else total(v, key) for k, v in node.items())
    if isinstance(node, list):
        return sum(total(v, key) for v in node)
    return 0


# ------------------------------------------------- OpenAI client, Anthropic upstream


async def test_openai_client_to_anthropic_upstream_non_streaming(env):
    r = await env.client.post(
        "/v1/chat/completions",
        json=chat(
            messages=[{"role": "system", "content": "rules"}, {"role": "user", "content": "q"}]
        ),
        headers=AUTH,
    )
    assert r.status_code == 200
    body = r.json()
    assert (
        body["object"] == "chat.completion"
        and body["choices"][0]["message"]["content"] == "hello there"
    )
    assert (
        body["usage"]["prompt_tokens"] == 16
        and body["usage"]["prompt_tokens_details"]["cached_tokens"] == 4
    )
    sent = env.fake.last
    assert sent["path"] == "/v1/messages"
    assert sent["headers"]["x-api-key"] == "ant-secret"
    assert sent["headers"]["anthropic-version"] == "2023-06-01"
    assert sent["headers"]["anthropic-beta"] == "beta-a"
    assert "authorization" not in sent["headers"]
    assert sent["body"]["model"] == "claude-real" and sent["body"]["max_tokens"] == 4096
    assert sent["body"]["system"][0]["text"] == "rules"
    assert sent["body"]["system"][0]["cache_control"] == {"type": "ephemeral"}  # prompt cache
    assert r.headers["x-attorouter-upstream"] == "claude"


async def test_openai_client_streaming_with_and_without_usage_chunk(env):
    r, text = await collect(
        env.client,
        "/v1/chat/completions",
        chat(stream=True, stream_options={"include_usage": True}),
        AUTH,
    )
    out = events(text)
    assert out[-1] == "[DONE]"
    content = "".join(
        c["choices"][0]["delta"].get("content") or "" for c in out[:-1] if c["choices"]
    )
    assert content == "Hello"
    assert out[-2]["usage"]["prompt_tokens"] == 16 and out[-2]["usage"]["completion_tokens"] == 5

    _, text = await collect(env.client, "/v1/chat/completions", chat(stream=True), AUTH)
    assert '"usage"' not in text and text.endswith("data: [DONE]\n\n")


async def test_tool_calls_stream_from_anthropic(env):
    _, text = await collect(env.client, "/v1/chat/completions", chat("tooler", stream=True), AUTH)
    out = events(text)
    calls = [
        c["choices"][0]["delta"]["tool_calls"][0]
        for c in out[:-1]
        if c["choices"] and "tool_calls" in c["choices"][0]["delta"]
    ]
    assert calls[0]["function"]["name"] == "lookup"
    assert "".join(c["function"]["arguments"] for c in calls) == '{"q": "x"}'
    assert [c["choices"][0]["finish_reason"] for c in out[:-1] if c["choices"]][-1] == "tool_calls"


async def test_unsupported_openai_features_are_a_clean_400(env):
    r = await env.client.post("/v1/chat/completions", json=chat(n=2), headers=AUTH)
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported_feature"
    assert env.fake.requests == []  # never reached the upstream


async def test_embeddings_cannot_go_to_an_anthropic_upstream(env):
    r = await env.client.post(
        "/v1/embeddings", json={"model": "sonnet", "input": "x"}, headers=AUTH
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported_endpoint"


async def test_upstream_errors_are_translated_for_the_openai_client(env):
    r = await env.client.post("/v1/chat/completions", json=chat("limited"), headers=AUTH)
    assert r.status_code == 429
    assert r.json() == {
        "error": {"message": "slow down", "type": "rate_limit_error", "param": None, "code": None}
    }


async def test_usage_statistics_count_cache_tokens(env):
    await env.client.post("/v1/chat/completions", json=chat(), headers=AUTH)
    raw = env.app.state.runtime.stats.raw()
    assert total(raw, "cached_tokens") >= 4 and total(raw, "prompt_tokens") >= 16


# ------------------------------------------------- Anthropic client, Anthropic upstream


async def test_messages_passthrough_changes_only_the_model_and_cache_markers(env):
    body = messages(system="rules", thinking={"type": "enabled", "budget_tokens": 2000})
    r = await env.client.post(
        "/v1/messages", json=body, headers={**X_AUTH, "anthropic-beta": "client-beta"}
    )
    assert r.status_code == 200
    assert r.json()["content"] == [{"type": "text", "text": "hello there"}]  # untouched
    sent = env.fake.last
    assert sent["path"] == "/v1/messages"
    assert sent["body"]["thinking"] == {"type": "enabled", "budget_tokens": 2000}
    assert sent["body"]["model"] == "claude-real"
    assert sent["body"]["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert sent["headers"]["anthropic-beta"] == "beta-a,client-beta"
    assert sent["headers"]["x-api-key"] == "ant-secret"  # never the client's key


async def test_messages_streaming_passthrough_is_byte_exact(env):
    r, text = await collect(env.client, "/v1/messages", messages(stream=True), X_AUTH)
    assert r.status_code == 200 and text.startswith("event: message_start")
    kinds = [e["type"] for e in events(text)]
    assert kinds[0] == "message_start" and kinds[-1] == "message_stop" and "ping" in kinds


async def test_messages_usage_is_recorded_from_anthropic_events(env):
    await collect(env.client, "/v1/messages", messages(stream=True), X_AUTH)
    raw = env.app.state.runtime.stats.raw()
    assert total(raw, "prompt_tokens") >= 16 and total(raw, "cached_tokens") >= 4


async def test_anthropic_errors_use_the_anthropic_shape(env):
    r = await env.client.post("/v1/messages", json=messages(), headers={"x-api-key": "wrong"})
    assert r.status_code == 401
    assert r.json()["type"] == "error" and r.json()["error"]["type"] == "authentication_error"
    r = await env.client.post("/v1/messages", json=messages("nope"), headers=X_AUTH)
    assert r.status_code == 404 and r.json()["error"]["type"] == "not_found_error"
    r = await env.client.post("/v1/messages", json={"model": "sonnet"}, headers={})
    assert r.json()["type"] == "error"


# ------------------------------------------------- Anthropic client, OpenAI upstream


async def test_messages_to_openai_upstream_non_streaming(env):
    body = messages("llama", system="rules", stop_sequences=["X"])
    r = await env.client.post("/v1/messages", json=body, headers=X_AUTH)
    assert r.status_code == 200
    reply = r.json()
    assert reply["type"] == "message" and reply["role"] == "assistant"
    assert reply["content"] == [{"type": "text", "text": "hello there"}]
    assert reply["stop_reason"] == "end_turn" and reply["usage"]["output_tokens"] == 2
    sent = env.fake.last
    assert sent["path"] == "/v1/chat/completions" and sent["body"]["model"] == "llama-real"
    assert sent["body"]["messages"][0] == {"role": "system", "content": "rules"}
    assert sent["body"]["stop"] == ["X"]


async def test_messages_to_openai_upstream_streaming(env):
    r, text = await collect(env.client, "/v1/messages", messages("llama", stream=True), X_AUTH)
    assert r.status_code == 200
    out = events(text)
    kinds = [e["type"] for e in out]
    assert kinds[0] == "message_start" and kinds[-1] == "message_stop"
    assert (
        "".join(e["delta"].get("text", "") for e in out if e["type"] == "content_block_delta")
        == "tok tok tok "
    )
    final = [e for e in out if e["type"] == "message_delta"][0]
    assert final["delta"]["stop_reason"] == "end_turn"
    assert final["usage"]["output_tokens"] == 3 and final["usage"]["cache_read_input_tokens"] == 5
    assert env.fake.last["body"]["stream_options"] == {"include_usage": True}


async def test_extended_thinking_cannot_go_to_an_openai_upstream(env):
    body = messages("llama", thinking={"type": "enabled", "budget_tokens": 2000})
    r = await env.client.post("/v1/messages", json=body, headers=X_AUTH)
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request_error"
    assert "extended thinking" in r.json()["error"]["message"]


# ------------------------------------------------- misc endpoints, retry, affinity


async def test_count_tokens_is_an_estimate(env):
    r = await env.client.post("/v1/messages/count_tokens", json=messages(), headers=X_AUTH)
    assert r.status_code == 200 and r.json()["input_tokens"] > 0
    assert env.fake.requests == []


async def test_models_in_anthropic_shape_when_asked_that_way(env):
    r = await env.client.get("/v1/models", headers=X_AUTH)
    body = r.json()
    assert body["has_more"] is False and body["data"][0]["type"] == "model"
    r = await env.client.get("/v1/models", headers=AUTH)
    assert r.json()["object"] == "list"


async def test_overloaded_anthropic_upstream_is_retried_on_the_next_tier(env):
    r = await env.client.post("/v1/chat/completions", json=chat("flaky"), headers=AUTH)
    assert r.status_code == 200 and r.headers["x-attorouter-upstream"] == "local"
    assert [q["path"] for q in env.fake.requests] == ["/v1/messages", "/v1/chat/completions"]


async def test_rate_limited_anthropic_upstream_reports_429_when_nothing_else_is_left(env):
    r = await env.client.post("/v1/messages", json=messages("limited"), headers=X_AUTH)
    assert r.status_code == 429 and r.json()["error"]["type"] == "rate_limit_error"


async def test_session_affinity_keeps_a_session_on_one_upstream(env):
    seen = []
    for _ in range(4):
        r = await env.client.post(
            "/v1/chat/completions", json=chat("pair"), headers={**AUTH, "x-session-id": "abc"}
        )
        seen.append(r.headers["x-attorouter-upstream"])
    assert len(set(seen)) == 1
    other = [
        (
            await env.client.post(
                "/v1/chat/completions", json=chat("pair"), headers={**AUTH, "x-session-id": f"s{i}"}
            )
        ).headers["x-attorouter-upstream"]
        for i in range(4)
    ]
    assert len(set(other)) == 2  # no session id repeats, so the sessions spread out
