"""Context windows read from llama.cpp's /props (``context: auto``)."""

import logging

import httpx
import pytest

from attorouter.config import ConfigError, parse_config
from attorouter.core.contexts import (
    ModelWindow,
    parse_loaded_models,
    parse_props,
    props_model,
    props_url,
)
from attorouter.service import create_service_app

from .support import OPEN_KEY, fake_upstream

LONG = {"model": "m", "messages": [{"role": "user", "content": "word " * 3000}], "stream": False}
SHORT = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": False}


def config(url: str, *, a_extra: str = "context: auto", b_extra: str = "") -> str:
    return (
        f"""
upstreams:
  - {{ name: a, type: openai, base_url: "{url}/v1", max_concurrent: 2, health: {{ probe: none }}, {a_extra} }}
  - {{ name: b, type: openai, base_url: "{url}/v1", max_concurrent: 2, health: {{ probe: none }}{b_extra} }}
routers:
  r: {{ tiers: [ {{ upstreams: [a] }}, {{ upstreams: [b] }} ] }}
models:
  - {{ name: m, router: r, members: [ a, b ] }}
"""
        + OPEN_KEY
    )


@pytest.fixture
async def env():
    async with fake_upstream() as upstream:
        app = create_service_app(parse_config(config(upstream.url)))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://s"
        ) as client:
            env = type("Env", (), {})()
            env.fake, env.client, env.runtime = upstream, client, app.state.runtime
            yield env
        await app.state.runtime.aclose()


async def served_by(env, body) -> str:
    r = await env.client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200, r.text
    return r.headers["x-attorouter-upstream"]


# ------------------------------------------------------------------ units


def test_props_replies_are_read_for_the_per_request_window():
    assert parse_props({"default_generation_settings": {"n_ctx": 8192}}) == 8192
    assert parse_props({"n_ctx": 4096}) == 4096
    for bad in ({}, [], None, {"default_generation_settings": {"n_ctx": 0}}, {"n_ctx": True}):
        assert parse_props(bad) is None


def test_loaded_models_are_read_from_a_models_listing_that_marks_them():
    listing = {
        "data": [
            {"id": "org/big-GGUF", "quant": "UD-Q8_K_XL", "loaded": True, "context_length": 32768},
            {"id": "org/small-GGUF", "quant": "Q4", "loaded": False, "context_length": 4096},
            {"id": "router/one", "status": {"value": "loaded"}},
            {"id": "router/two", "status": {"value": "unloaded"}},
        ]
    }
    assert parse_loaded_models(listing) == {
        "org/big-GGUF:UD-Q8_K_XL": ModelWindow(total=32768),
        "router/one": ModelWindow(total=None),
    }
    with_input = {
        "data": [
            {
                "id": "studio",
                "loaded": True,
                "context_length": 32768,
                "max_context_length": 131072,
                "max_input_tokens": 30000,
            }
        ]
    }
    assert parse_loaded_models(with_input) == {"studio": ModelWindow(total=32768, max_input=30000)}
    assert parse_loaded_models({"data": [{"id": "a"}, {"id": "b"}]}) is None  # nothing marked
    assert parse_loaded_models({"data": [{"id": "a", "loaded": False}]}) == {}
    assert parse_loaded_models([]) is None


def test_props_names_the_loaded_model():
    assert props_model({"model_alias": "qwen", "model_path": "/m/x.gguf"}) == "qwen"
    assert props_model({"model_path": "/models/Qwen3-35B-Q8.gguf"}) == "Qwen3-35B-Q8.gguf"
    assert props_model({}) is None and props_model(None) is None


def test_props_lives_next_to_v1():
    cfg = parse_config(config("http://host:8080")).config
    assert props_url(cfg.upstreams[0]) == "http://host:8080/props"
    cfg = parse_config(config("http://host:8080/prefix")).config
    assert props_url(cfg.upstreams[0]) == "http://host:8080/prefix/props"


def test_config_rules_for_auto():
    cfg = parse_config(config("http://x", a_extra="context: auto, context_poll: 5s")).config
    assert cfg.upstreams[0].context == "auto" and cfg.upstreams[0].context_poll == 5
    assert cfg.models[0].members[0].context is None  # discovered at runtime, not baked in
    numeric = parse_config(config("http://x", a_extra="context: 4096")).config
    assert numeric.models[0].members[0].context == 4096

    ollama = config("http://x").replace("name: a, type: openai", "name: a, type: ollama")
    with pytest.raises(ConfigError, match="only applies to type: openai"):
        parse_config(ollama)
    with pytest.raises(ConfigError, match="only applies with context: auto"):
        parse_config(config("http://x", a_extra="context: 4096, context_poll: 5s"))
    with pytest.raises(ConfigError, match="greater than zero"):
        parse_config(config("http://x", a_extra="context: auto, context_poll: 0s"))


# --------------------------------------------------------------- discovery


async def test_nothing_is_filtered_until_the_window_is_known(env):
    assert await served_by(env, LONG) == "a"  # no /props answer yet: treated as unlimited
    assert env.runtime.context_windows.get("a") is None


async def test_the_discovered_window_steers_long_prompts_away(env):
    env.fake.n_ctx = 2000
    await env.runtime.context_poller.poll_once("a")
    assert env.runtime.context_windows.get("a") == 2000
    assert await served_by(env, SHORT) == "a"
    assert await served_by(env, LONG) == "b"


async def test_a_restart_with_a_different_window_is_picked_up(env):
    env.fake.n_ctx = 2000
    await env.runtime.context_poller.poll_once("a")
    assert await served_by(env, LONG) == "b"

    env.fake.n_ctx = 100_000  # restarted with a bigger window
    await env.runtime.context_poller.poll_once("a")
    assert await served_by(env, LONG) == "a"

    env.fake.n_ctx = 2000  # and back down again
    await env.runtime.context_poller.poll_once("a")
    assert await served_by(env, LONG) == "b"


async def test_context_window_changes_are_logged_only_for_real_changes(env, caplog):
    env.fake.n_ctx = 2000
    with caplog.at_level(logging.INFO, logger="attorouter.contexts"):
        await env.runtime.context_poller.poll_once("a")
        caplog.clear()
        await env.runtime.context_poller.poll_once("a")

    assert not [r for r in caplog.records if "context window" in r.message]

    env.fake.n_ctx = 3000
    with caplog.at_level(logging.INFO, logger="attorouter.contexts"):
        await env.runtime.context_poller.poll_once("a")

    records = [r for r in caplog.records if "context window changed" in r.message]
    assert len(records) == 1
    assert records[0].levelno == logging.INFO
    assert "from 2000 to 3000 tokens" in records[0].message


async def test_a_failed_poll_keeps_the_last_known_window(env):
    env.fake.n_ctx = 2000
    await env.runtime.context_poller.poll_once("a")
    env.fake.props_status = 500
    await env.runtime.context_poller.poll_once("a")
    assert env.runtime.context_windows.get("a") == 2000


async def test_the_window_is_shown_on_the_upstream_view_and_in_the_dry_run(env):
    env.fake.n_ctx = 2048
    await env.runtime.context_poller.poll_once("a")
    assert env.runtime.upstream_view("a")["context"] == 2048
    assert env.runtime.upstream_view("b")["context"] is None
    assert env.runtime.scheduler.context_for("a", None) == 2048
    assert env.runtime.scheduler.context_for("a", 512) == 512  # the config always wins


async def test_a_window_written_in_the_config_beats_the_discovered_one():
    async with fake_upstream() as upstream:
        upstream.n_ctx = 2000
        cfg = config(upstream.url).replace(
            "members: [ a, b ] }", "members: [ { upstream: a, context: 200000 }, b ] }"
        )
        app = create_service_app(parse_config(cfg))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://s"
        ) as client:
            await app.state.runtime.context_poller.poll_once("a")
            r = await client.post("/v1/chat/completions", json=LONG)
            assert r.headers["x-attorouter-upstream"] == "a"
        await app.state.runtime.aclose()


async def test_a_new_window_wakes_queued_requests_and_is_published(env):
    seen = []
    runtime = env.runtime
    sub = runtime.monitor.subscribe()
    env.fake.n_ctx = 3000
    await runtime.context_poller.poll_once("a")
    while not sub.queue.empty():
        seen.append(sub.queue.get_nowait())
    assert any(e["type"] == "upstream.update" and e["context"] == 3000 for e in seen)


async def test_every_loaded_model_is_listed_with_its_window(env):
    env.fake.n_ctx = 8192
    env.fake.models_listing = {
        "data": [
            {"id": "big", "loaded": True, "context_length": 32768},
            {"id": "small", "loaded": True, "context_length": 4096},
            {"id": "idle", "loaded": False, "context_length": 999},
        ]
    }
    await env.runtime.context_poller.poll_once("a")
    # default_output 1024 → calculated max_input = total − 1024
    assert env.runtime.upstream_view("a")["loaded_models"] == [
        {
            "model": "big",
            "context": 32768,
            "total": 32768,
            "max_input": 31744,
            "max_input_calculated": True,
        },
        {
            "model": "small",
            "context": 4096,
            "total": 4096,
            "max_input": 3072,
            "max_input_calculated": True,
        },
    ]
    assert env.runtime.upstream_view("a")["context"] == 8192
    assert env.runtime.upstream_view("b")["loaded_models"] is None  # not polled


async def test_loaded_model_display_uses_runtime_window_not_absolute_max(env):
    env.fake.n_ctx = 65_200
    env.fake.models_listing = {
        "data": [
            {
                "id": "studio",
                "loaded": True,
                "context_length": 65_200,
                "max_context_length": 211_200,
            }
        ]
    }
    await env.runtime.context_poller.poll_once("a")
    assert env.runtime.upstream_view("a")["loaded_models"] == [
        {
            "model": "studio",
            "context": 65_200,
            "total": 65_200,
            "max_input": 64_176,
            "max_input_calculated": True,
        }
    ]


async def test_a_single_model_server_shows_the_model_props_names_with_its_window(env):
    env.fake.n_ctx = 8192
    env.fake.props_extra = {"model_alias": "qwen3"}
    await env.runtime.context_poller.poll_once("a")
    assert env.runtime.upstream_view("a")["loaded_models"] == [
        {
            "model": "qwen3",
            "context": 8192,
            "total": 8192,
            "max_input": 7168,
            "max_input_calculated": True,
        }
    ]


async def test_one_loaded_model_without_a_window_gets_the_props_window(env):
    env.fake.n_ctx = 8192
    env.fake.models_listing = {"data": [{"id": "only", "loaded": True}]}
    await env.runtime.context_poller.poll_once("a")
    assert env.runtime.upstream_view("a")["loaded_models"] == [
        {
            "model": "only",
            "context": 8192,
            "total": 8192,
            "max_input": 7168,
            "max_input_calculated": True,
        }
    ]
