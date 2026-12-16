"""What each model can do: discovered or declared, used to place requests, and reported."""

import httpx
import pytest

from attorouter.admin import create_admin_app
from attorouter.config import ConfigError, parse_config
from attorouter.core.capabilities import (
    anthropic_caps,
    guaranteed,
    ollama_caps,
    props_caps,
    required,
    superset,
)
from attorouter.service import create_service_app

from .support import OPEN_KEY, fake_upstream

IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {}}}]

# ------------------------------------------------------------------ units


def test_a_request_needs_tools_when_it_offers_some_and_vision_when_it_carries_an_image():
    chat = "/chat/completions"
    assert required(chat, {"messages": [{"role": "user", "content": "hi"}]}) == frozenset()
    assert required(chat, {"messages": [], "tools": []}) == frozenset()
    assert required(chat, {"messages": [], "tools": TOOLS}) == {"tools"}
    assert required(chat, {"messages": [{"role": "user", "content": [IMAGE]}]}) == {"vision"}
    audio = {"type": "input_audio", "input_audio": {"data": "", "format": "wav"}}
    both = {"messages": [{"role": "user", "content": [IMAGE, audio]}], "tools": TOOLS}
    assert required(chat, both) == {"tools", "vision", "audio"}


def test_images_are_found_in_every_api_shape():
    assert required("/api/chat", {"messages": [{"role": "user", "images": ["AAAA"]}]}) == {"vision"}
    assert required("/api/generate", {"prompt": "x", "images": ["AAAA"]}) == {"vision"}
    block = {"type": "image", "source": {"type": "base64", "data": "AAAA"}}
    assert required("/messages", {"messages": [{"role": "user", "content": [block]}]}) == {"vision"}
    nested = {"type": "tool_result", "content": [block]}
    assert required("/messages", {"messages": [{"role": "user", "content": [nested]}]}) == {
        "vision"
    }
    item = {"role": "user", "content": [{"type": "input_image", "image_url": "x"}]}
    assert required("/responses", {"input": [item]}) == {"vision"}
    assert required("/embeddings", {"input": "x", "tools": TOOLS}) == frozenset()


def test_what_a_server_lists_is_complete_for_what_it_covers():
    caps = ollama_caps({"capabilities": ["completion", "tools", "thinking"]})
    assert caps.yes == {"tools", "thinking"} and caps.no == {"vision"}  # audio: not its business
    assert ollama_caps({"details": {}}) is None
    claude = anthropic_caps(
        {
            "type": "model",
            "capabilities": {"image_input": {"supported": True}, "thinking": {"supported": False}},
        }
    )
    assert claude.yes == {"tools", "vision"} and claude.no == {"thinking"}
    assert anthropic_caps({"type": "model"}).yes == {"tools"}  # nothing said about the others
    llama = props_caps(
        {
            "modalities": {"vision": True, "audio": False},
            "chat_template_caps": {"supports_tools": 1},
        }
    )
    assert llama.yes == {"vision"} and llama.no == {"audio"}  # a non-boolean says nothing
    assert props_caps({"modalities": {}}) is None


def test_superset_and_guaranteed_over_members():
    a, b = ollama_caps({"capabilities": ["tools"]}), ollama_caps({"capabilities": ["vision"]})
    assert superset([a, b]) == {"tools", "vision"}
    assert guaranteed([a, b]) == frozenset()
    assert guaranteed([a, a]) == {"tools"}


def test_a_group_default_reaches_members_that_do_not_say_and_the_rest_keep_theirs():
    cfg = parse_config(
        """
upstreams:
  - { name: a, type: openai, base_url: "http://a/v1", max_concurrent: 2, health: { probe: none } }
  - { name: b, type: openai, base_url: "http://b/v1", max_concurrent: 2, health: { probe: none } }
routers:
  r: { tiers: [ { upstreams: [a, b] } ] }
models:
  - { name: m, router: r, capabilities: tools, members: [ a, { upstream: b, capabilities: [vision] } ] }
"""
        + OPEN_KEY
    )
    a, b = cfg.config.models[0].members
    assert a.capabilities == ["tools"] and b.capabilities == ["vision"]
    with pytest.raises(ConfigError):
        parse_config(
            """
upstreams:
  - { name: a, type: openai, base_url: "http://a/v1", max_concurrent: 2, health: { probe: none } }
routers:
  r: { tiers: [ { upstreams: [a] } ] }
models:
  - { name: m, router: r, members: [ { upstream: a, capabilities: [flying] } ] }
"""
            + OPEN_KEY
        )


# ------------------------------------------------------------------ placement

CONFIG = (
    """
upstreams:
  - { name: blind, type: openai, base_url: "http://x/v1", max_concurrent: 4, health: { probe: none } }
  - { name: sighted, type: openai, base_url: "http://y/v1", max_concurrent: 4, health: { probe: none } }
  - { name: unsure, type: openai, base_url: "http://z/v1", max_concurrent: 4, health: { probe: none } }
routers:
  first: { tiers: [ { upstreams: [blind, sighted, unsure], select: first } ] }
models:
  - name: m
    router: first
    members:
      - { upstream: blind, capabilities: [tools] }
      - { upstream: sighted, capabilities: [tools, vision] }
      - { upstream: unsure }
  - name: plain
    router: first
    members: [ { upstream: blind, capabilities: [tools] } ]
"""
    + OPEN_KEY
)

SEE = {"model": "m", "messages": [{"role": "user", "content": [IMAGE]}]}
TALK = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture
async def env():
    async with fake_upstream() as fake:
        text = CONFIG.replace("http://x/v1", f"{fake.url}/v1")
        text = text.replace("http://y/v1", f"{fake.url}/v1").replace(
            "http://z/v1", f"{fake.url}/v1"
        )
        app = create_service_app(parse_config(text))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://s"
        ) as client:
            e = type("Env", (), {})()
            e.fake, e.client, e.runtime = fake, client, app.state.runtime
            yield e
        await app.state.runtime.aclose()


async def test_a_member_known_to_lack_what_the_request_needs_is_skipped(env):
    r = await env.client.post("/v1/chat/completions", json=SEE)
    assert r.status_code == 200
    assert r.headers["x-attorouter-upstream"] == "sighted"  # blind lacks vision; unsure is a gamble


async def test_a_request_that_needs_nothing_still_follows_the_router(env):
    r = await env.client.post("/v1/chat/completions", json=TALK)
    assert r.headers["x-attorouter-upstream"] == "blind"


async def test_a_member_that_might_is_used_when_none_is_sure(env):
    env.runtime.groups["m"].members[1].capabilities = ["tools"]  # sighted no longer sees
    env.runtime.scheduler.reconfigure(env.runtime.config)
    r = await env.client.post("/v1/chat/completions", json=SEE)
    assert r.status_code == 200 and r.headers["x-attorouter-upstream"] == "unsure"


async def test_when_every_member_lacks_it_the_request_is_refused_up_front(env):
    r = await env.client.post("/v1/chat/completions", json={**SEE, "model": "plain"})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "unsupported_capability"
    assert "vision" in r.json()["error"]["message"] and "blind" in r.json()["error"]["message"]
    assert env.fake.requests == []


async def test_the_dry_run_shows_the_capability_verdicts(env):
    admin = create_admin_app(env.runtime.loaded, env.runtime)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=admin), base_url="http://127.0.0.1:4001"
    ) as c:
        r = await c.post("/admin/route/dry-run", json={"model": "m", "require": ["vision"]})
    members = {m["upstream"]: m for m in r.json()["tiers"][0]["members"]}
    assert members["blind"]["verdict"] == "not used: it does not support vision"
    assert r.json()["required_capabilities"] == ["vision"]
    assert "preferring members known to support" in r.json()["outcome"]
    assert "sighted" in r.json()["outcome"] and "unsure" not in r.json()["outcome"]


# ------------------------------------------------------------------ reporting


async def test_models_report_the_superset_and_what_is_guaranteed(env):
    data = {m["id"]: m for m in (await env.client.get("/v1/models")).json()["data"]}
    assert data["m"]["capabilities"] == ["tools", "vision"]  # blind has no vision, sighted has
    assert data["m"]["capabilities_guaranteed"] == []  # unsure says nothing, so nothing is sure
    assert data["plain"]["capabilities"] == data["plain"]["capabilities_guaranteed"] == ["tools"]


async def test_ollama_show_and_the_anthropic_listing_carry_them_too(env):
    shown = (await env.client.post("/api/show", json={"model": "m"})).json()
    assert shown["capabilities"] == ["completion", "tools", "vision"]
    assert shown["capabilities_guaranteed"] == []
    anthropic = {"anthropic-version": "2023-06-01"}
    one = (await env.client.get("/v1/models/m", headers=anthropic)).json()
    assert one["capabilities"] == {"image_input": {"supported": True}}  # thinking: unknown
    plain = (await env.client.get("/v1/models/plain", headers=anthropic)).json()
    assert plain["capabilities"] == {
        "image_input": {"supported": False},
        "thinking": {"supported": False},
    }


async def test_a_model_nothing_is_known_about_reports_no_capabilities():
    app = create_service_app(
        parse_config(
            """
upstreams:
  - { name: a, type: openai, base_url: "http://a/v1", max_concurrent: 2, health: { probe: none } }
routers:
  r: { tiers: [ { upstreams: [a] } ] }
models:
  - { name: m, router: r, members: [ a ] }
"""
            + OPEN_KEY
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://s"
    ) as client:
        data = (await client.get("/v1/models/m")).json()
    assert "capabilities" not in data
    await app.state.runtime.aclose()


# ------------------------------------------------------------------ discovery


async def test_ollama_and_anthropic_and_llama_cpp_are_asked_what_their_models_can_do():
    async with fake_upstream() as ollama, fake_upstream() as claude, fake_upstream() as llama:
        ollama.show_caps = {"vl": ["completion", "vision", "tools"], "text": ["completion"]}
        claude.anthropic_models = {
            "sonnet": {
                "type": "model",
                "capabilities": {"image_input": {"supported": True}},
            }
        }
        llama.n_ctx = 8192
        llama.props_extra = {"modalities": {"vision": False, "audio": False}}
        text = (
            f"""
upstreams:
  - {{ name: o, type: ollama, base_url: "{ollama.url}", max_concurrent: 2, health: {{ probe: none }} }}
  - {{ name: c, type: anthropic, base_url: "{claude.url}", max_concurrent: 2, api_key: k, health: {{ probe: none }} }}
  - {{ name: l, type: openai, base_url: "{llama.url}/v1", max_concurrent: 2, context: auto, health: {{ probe: none }} }}
routers:
  r: {{ tiers: [ {{ upstreams: [o, c, l] }} ] }}
models:
  - {{ name: vl, router: r, members: [ o ] }}
  - {{ name: text, router: r, members: [ o ] }}
  - {{ name: sonnet, router: r, members: [ c ] }}
  - {{ name: local, router: r, members: [ l ] }}
"""
            + OPEN_KEY
        )
        app = create_service_app(parse_config(text))
        runtime = app.state.runtime
        for name in ("o", "c"):
            await runtime.capability_poller.poll_once(name)
        await runtime.context_poller.poll_once("l")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://s"
        ) as client:
            data = {m["id"]: m for m in (await client.get("/v1/models")).json()["data"]}
        await runtime.aclose()
        assert data["vl"]["capabilities"] == ["tools", "vision"]
        assert data["text"]["capabilities"] == [] and data["text"]["capabilities_guaranteed"] == []
        assert data["sonnet"]["capabilities"] == ["tools", "vision"]
        assert data["local"]["capabilities"] == []  # /props says no vision, no audio


async def test_an_unreachable_upstream_keeps_what_was_learnt():
    async with fake_upstream() as ollama:
        ollama.show_caps = {"vl": ["vision"]}
        text = (
            f"""
upstreams:
  - {{ name: o, type: ollama, base_url: "{ollama.url}", max_concurrent: 2, health: {{ probe: none }} }}
routers:
  r: {{ tiers: [ {{ upstreams: [o] }} ] }}
models:
  - {{ name: vl, router: r, members: [ o ] }}
"""
            + OPEN_KEY
        )
        app = create_service_app(parse_config(text))
        runtime = app.state.runtime
        await runtime.capability_poller.poll_once("o")
        ollama.show_caps = {}  # now it 404s
        await runtime.capability_poller.poll_once("o")
        target = runtime.candidates(runtime.groups["vl"])[0]
        assert runtime.member_capabilities(target).yes == {"vision"}
        await runtime.aclose()


# ------------------------------------------------------------------ the monitor


async def test_the_monitor_records_how_the_client_called_and_what_the_request_needed(env):
    await env.client.post("/v1/chat/completions", json={**SEE, "stream": True})
    await env.client.post(
        "/v1/messages", json={**TALK, "max_tokens": 5, "tools": TOOLS}, headers={"x-api-key": ""}
    )
    seen = {t.endpoint: t for t in env.runtime.monitor.recent}
    chat = seen["chat"].to_dict()
    assert (chat["api"], chat["needs"], chat["stream"]) == ("openai", ["vision"], True)
    assert chat["upstream_type"] == "openai"
    messages = seen["messages"].to_dict()
    assert (messages["api"], messages["needs"], messages["stream"]) == (
        "anthropic",
        ["tools"],
        False,
    )
