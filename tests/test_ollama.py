"""Ollama's native client API: passthrough to Ollama upstreams, translation for the rest."""

import json

import httpx
import pytest

from attorouter.config import parse_config
from attorouter.proxy import ollama
from attorouter.service import create_service_app

from .support import fake_upstream
from .test_anthropic import total

AUTH = {"authorization": "Bearer kitchen-secret-123456"}


def config(url: str, *, strict: bool = True) -> str:
    return f"""
adapters: {{ strict: {str(strict).lower()} }}
upstreams:
  - name: ollama
    type: ollama
    base_url: "{url}"
    max_concurrent: 2
    health: {{ probe: none }}
  - name: local
    type: openai
    base_url: "{url}/v1"
    max_concurrent: 2
    health: {{ probe: none }}
  - name: claude
    type: anthropic
    base_url: "{url}"
    api_key: ant-secret
    max_concurrent: 2
    health: {{ probe: none }}
routers:
  nat: {{ tiers: [ {{ upstreams: [ollama] }} ] }}
  loc: {{ tiers: [ {{ upstreams: [local] }} ] }}
  anth: {{ tiers: [ {{ upstreams: [claude] }} ] }}
keys:
  - {{ name: kitchen, key: kitchen-secret-123456, priority: 100 }}
models:
  - {{ name: native, router: nat, members: [ {{ upstream: ollama, model: llama3:8b }} ] }}
  - {{ name: llama, router: loc, members: [ {{ upstream: local, model: llama-real }} ] }}
  - {{ name: tooler, router: loc, members: [ {{ upstream: local, model: tool-call }} ] }}
  - {{ name: flaky, router: loc, members: [ {{ upstream: local, model: boom-500 }} ] }}
  - {{ name: embedder, router: loc, kind: embedding, members: [ {{ upstream: local, model: embed-real }} ] }}
  - {{ name: reranker, router: loc, kind: rerank, members: [ {{ upstream: local, model: rr }} ] }}
  - {{ name: sonnet, router: anth, members: [ {{ upstream: claude, model: claude-real }} ] }}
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


def asked(model="llama", **extra):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], **extra}


async def lines(client, path, body):
    async with client.stream("POST", path, json=body, headers=AUTH) as r:
        text = "".join([part async for part in r.aiter_text()])
    return r, [json.loads(line) for line in text.splitlines() if line.strip()]


# ------------------------------------------------------- native upstream: passthrough


async def test_native_chat_is_passed_through_with_the_member_model(env):
    r, out = await lines(env.client, "/api/chat", asked("native"))
    assert r.status_code == 200
    assert [o["message"]["content"] for o in out] == ["hello ", "there", ""]
    assert out[-1]["done"] is True
    sent = env.fake.last
    assert sent["path"] == "/api/chat" and sent["body"]["model"] == "llama3:8b"
    assert "stream" not in sent["body"]  # untouched: Ollama streams by default


async def test_native_usage_is_read_from_the_final_object(env):
    await lines(env.client, "/api/chat", asked("native"))
    raw = env.app.state.runtime.stats.raw()
    assert total(raw, "prompt_tokens") >= 13 and total(raw, "completion_tokens") >= 4


async def test_native_non_streaming_chat(env):
    r = await env.client.post("/api/chat", json=asked("native", stream=False), headers=AUTH)
    assert r.json()["message"]["content"] == "hello there"
    assert total(env.app.state.runtime.stats.raw(), "prompt_tokens") >= 13


async def test_a_latest_tag_resolves_to_the_group(env):
    r = await env.client.post("/api/chat", json=asked("native:latest", stream=False), headers=AUTH)
    assert r.status_code == 200 and env.fake.last["body"]["model"] == "llama3:8b"


async def test_native_errors_use_ollamas_shape(env):
    r = await env.client.post("/api/chat", json=asked("nope"), headers=AUTH)
    assert r.status_code == 404 and set(r.json()) == {"error"}
    assert "nope" in r.json()["error"]
    r = await env.client.post("/api/chat", json=asked("native"))
    assert r.status_code == 401 and isinstance(r.json()["error"], str)


# ------------------------------------------------------- translated to an OpenAI upstream


async def test_chat_to_an_openai_upstream_streams_ndjson(env):
    r, out = await lines(env.client, "/api/chat", asked("llama"))
    assert r.headers["content-type"].startswith("application/x-ndjson")
    assert "".join(o["message"]["content"] for o in out if not o["done"]) == "tok tok tok "
    final = out[-1]
    assert final["done"] is True and final["done_reason"] == "stop"
    assert final["prompt_eval_count"] == 11 and final["eval_count"] == 3
    assert final["model"] == "llama"
    sent = env.fake.last
    assert sent["path"] == "/v1/chat/completions" and sent["body"]["model"] == "llama-real"
    assert sent["body"]["stream"] is True
    assert sent["body"]["stream_options"] == {"include_usage": True}


async def test_chat_to_an_openai_upstream_non_streaming(env):
    r = await env.client.post("/api/chat", json=asked(stream=False), headers=AUTH)
    body = r.json()
    assert body["done"] is True and body["message"] == {
        "role": "assistant",
        "content": "hello there",
    }
    assert body["prompt_eval_count"] == 7 and body["eval_count"] == 2
    assert env.fake.last["body"]["stream"] is False


async def test_options_format_images_and_tool_history_are_translated(env):
    messages = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "what is this?", "images": ["iVBORabc"]},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "weather", "arguments": {"city": "Paris"}}}],
        },
        {"role": "tool", "tool_name": "weather", "content": "sunny"},
    ]
    r = await env.client.post(
        "/api/chat",
        json={
            "model": "llama",
            "messages": messages,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2, "num_predict": 50, "stop": ["x"], "num_ctx": 4096},
            "keep_alive": "5m",
            "tools": [{"type": "function", "function": {"name": "weather"}}],
        },
        headers=AUTH,
    )
    assert r.status_code == 200
    sent = env.fake.last["body"]
    assert sent["temperature"] == 0.2 and sent["max_tokens"] == 50 and sent["stop"] == ["x"]
    assert "num_ctx" not in sent and "keep_alive" not in sent
    assert sent["response_format"] == {"type": "json_object"}
    assert sent["tools"][0]["function"]["name"] == "weather"
    user = sent["messages"][1]["content"]
    assert user[0] == {"type": "text", "text": "what is this?"}
    assert user[1]["image_url"]["url"] == "data:image/png;base64,iVBORabc"
    call = sent["messages"][2]["tool_calls"][0]
    assert call["function"] == {"name": "weather", "arguments": '{"city": "Paris"}'}
    assert sent["messages"][2]["content"] is None
    assert sent["messages"][3] == {"role": "tool", "tool_call_id": call["id"], "content": "sunny"}


async def test_a_json_schema_format_becomes_a_response_format(env):
    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    await env.client.post("/api/chat", json=asked(stream=False, format=schema), headers=AUTH)
    assert env.fake.last["body"]["response_format"]["json_schema"]["schema"] == schema


async def test_tool_calls_come_back_with_object_arguments(env):
    r = await env.client.post("/api/chat", json=asked("tooler", stream=False), headers=AUTH)
    message = r.json()["message"]
    assert message["tool_calls"][0]["function"] == {
        "name": "weather",
        "arguments": {"city": "Paris"},
    }
    r, out = await lines(env.client, "/api/chat", asked("tooler"))
    calls = [o["message"]["tool_calls"] for o in out if o["message"].get("tool_calls")]
    assert calls[0][0]["function"] == {"name": "weather", "arguments": {"city": "Paris"}}
    assert out[-1]["done"] is True and out[-1]["eval_count"] == 6


async def test_untranslatable_fields_are_rejected_when_strict(env):
    r = await env.client.post(
        "/api/chat", json=asked(options={"mirostat": 2}, stream=False), headers=AUTH
    )
    assert r.status_code == 400
    assert "mirostat" in r.json()["error"] and "adapters.strict" in r.json()["error"]
    assert env.fake.requests == []


async def test_upstream_errors_become_ollama_errors(env):
    r = await env.client.post("/api/chat", json=asked("flaky", stream=False), headers=AUTH)
    assert r.status_code == 500 and r.json() == {"error": "kaboom"}


async def test_generate_to_an_openai_upstream(env):
    r = await env.client.post(
        "/api/generate",
        json={"model": "llama", "system": "terse", "prompt": "why?", "stream": False},
        headers=AUTH,
    )
    body = r.json()
    assert body["done"] is True and body["response"] == "hello there"
    assert env.fake.last["body"]["messages"] == [
        {"role": "system", "content": "terse"},
        {"role": "user", "content": "why?"},
    ]
    r, out = await lines(env.client, "/api/generate", {"model": "llama", "prompt": "hi"})
    assert "".join(o["response"] for o in out) == "tok tok tok "
    assert out[-1]["done"] is True


async def test_generate_features_with_no_equivalent_are_rejected(env):
    r = await env.client.post(
        "/api/generate", json={"model": "llama", "prompt": "x", "raw": True}, headers=AUTH
    )
    assert r.status_code == 400 and "raw" in r.json()["error"]


async def test_embed_translates_both_ways(env):
    r = await env.client.post(
        "/api/embed", json={"model": "embedder", "input": ["a", "b"]}, headers=AUTH
    )
    body = r.json()
    assert body["embeddings"] == [[0.1, 0.2], [0.2, 0.2]] and body["prompt_eval_count"] == 5
    assert env.fake.last["path"] == "/v1/embeddings"
    assert env.fake.last["body"] == {"model": "embed-real", "input": ["a", "b"]}
    r = await env.client.post(
        "/api/embeddings", json={"model": "embedder", "prompt": "a"}, headers=AUTH
    )
    assert r.json() == {"embedding": [0.1, 0.2]}


async def test_the_kind_check_applies_to_native_endpoints(env):
    r = await env.client.post("/api/chat", json=asked("reranker"), headers=AUTH)
    assert r.status_code == 400 and "model_kind_mismatch" not in r.json()["error"]
    assert "serves" in r.json()["error"]


# ------------------------------------------------------- translated to an Anthropic upstream


async def test_chat_to_an_anthropic_upstream(env):
    r = await env.client.post(
        "/api/chat",
        json=asked("sonnet", stream=False, options={"num_predict": 77}),
        headers=AUTH,
    )
    body = r.json()
    assert r.status_code == 200 and body["message"]["content"] == "hello there"
    assert body["done"] is True and body["prompt_eval_count"] > 0
    sent = env.fake.last
    assert sent["path"] == "/v1/messages" and sent["body"]["model"] == "claude-real"
    assert sent["body"]["max_tokens"] == 77


async def test_streaming_chat_through_both_translators(env):
    r, out = await lines(env.client, "/api/chat", asked("sonnet"))
    assert r.headers["content-type"].startswith("application/x-ndjson")
    assert "".join(o["message"]["content"] for o in out if not o["done"])
    assert out[-1]["done"] is True and out[-1]["eval_count"] > 0
    assert env.fake.last["body"]["stream"] is True


async def test_embeddings_cannot_reach_an_anthropic_upstream(env):
    r = await env.client.post("/api/embed", json={"model": "sonnet", "input": "a"}, headers=AUTH)
    assert r.status_code == 400 and "Anthropic" in r.json()["error"]


# ------------------------------------------------------- listings


async def test_tags_lists_chat_and_embedding_groups_only(env):
    r = await env.client.get("/api/tags", headers=AUTH)
    names = [m["name"] for m in r.json()["models"]]
    assert "llama" in names and "embedder" in names and "reranker" not in names


async def test_show_ps_and_version(env):
    r = await env.client.post("/api/show", json={"model": "embedder"}, headers=AUTH)
    assert r.json()["capabilities"] == ["embedding"]
    r = await env.client.post("/api/show", json={"model": "llama"}, headers=AUTH)
    assert r.json()["capabilities"] == ["completion"]
    assert (await env.client.get("/api/ps", headers=AUTH)).json() == {"models": []}
    assert "version" in (await env.client.get("/api/version", headers=AUTH)).json()
    r = await env.client.post("/api/show", json={"model": "nope"}, headers=AUTH)
    assert r.status_code == 404 and isinstance(r.json()["error"], str)


# ------------------------------------------------------- translator units


def test_stream_translation_without_a_done_marker_still_finishes():
    from attorouter.proxy.streams import OpenAIToOllama

    t = OpenAIToOllama("m", "chat")
    out = t.feed(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
    out += t.feed(b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n')
    out += t.finish()
    objects = [json.loads(x) for x in out.splitlines()]
    assert objects[0]["message"]["content"] == "hi"
    assert objects[-1]["done"] is True and objects[-1]["done_reason"] == "length"


def test_the_latest_tag_is_only_stripped_for_ollama_paths():
    class Runtime:
        groups = {"a": object()}

    from attorouter.proxy.routes import ollama_name

    assert ollama_name(Runtime(), "/api/chat", "a:latest") == "a"  # type: ignore[arg-type]
    assert ollama_name(Runtime(), "/chat/completions", "a:latest") == "a:latest"  # type: ignore[arg-type]
    assert ollama_name(Runtime(), "/api/chat", "b:latest") == "b:latest"  # type: ignore[arg-type]


def test_ollama_options_are_mapped_in_strict_and_relaxed_modes():
    _, payload = ollama.to_openai(
        "/api/chat",
        {"model": "m", "messages": [], "options": {"top_k": 5, "temperature": 1}},
        strict=False,
    )
    assert payload["temperature"] == 1 and "top_k" not in payload
