"""Model-loaded-aware tiebreak between Ollama members."""

import httpx
import pytest

from attorouter.config import parse_config
from attorouter.core.loaded import LoadedModels
from attorouter.service import create_service_app

from .support import OPEN_KEY, fake_upstream

BODY = {"model": "llama", "messages": [{"role": "user", "content": "hi"}], "stream": False}


def config(url1: str, url2: str, select: str) -> str:
    return (
        f"""
upstreams:
  - {{ name: o1, type: ollama, base_url: "{url1}", max_concurrent: 4, health: {{ probe: none }}, loaded_poll: 0 }}
  - {{ name: o2, type: ollama, base_url: "{url2}", max_concurrent: 4, health: {{ probe: none }}, loaded_poll: 0 }}
routers:
  r: {{ tiers: [ {{ upstreams: [o1, o2], select: {select} }} ] }}
models:
  - {{ name: llama, router: r, members: [ {{ upstream: o1, model: "llama3:8b" }}, {{ upstream: o2, model: "llama3:8b" }} ] }}
"""
        + OPEN_KEY
    )


@pytest.fixture(params=["round_robin", "random", "least_busy"])
async def env(request):
    async with fake_upstream() as one, fake_upstream() as two:
        app = create_service_app(parse_config(config(one.url, two.url, request.param)))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://s"
        ) as client:
            env = type("Env", (), {})()
            env.one, env.two, env.client, env.app = one, two, client, app
            env.runtime = app.state.runtime
            yield env
        await app.state.runtime.aclose()


async def send(env, count=6):
    for _ in range(count):
        r = await env.client.post("/v1/chat/completions", json=BODY)
        assert r.status_code == 200


# ------------------------------------------------------------------ units


def test_latest_is_the_same_model():
    loaded = LoadedModels()
    loaded.replace("a", ["llama3:latest", "phi:3b"])
    assert loaded.is_loaded("a", "llama3") and loaded.is_loaded("a", "llama3:latest")
    assert loaded.is_loaded("a", "phi:3b") and not loaded.is_loaded("a", "phi")
    assert loaded.known("a") and not loaded.known("b")


def test_a_replace_reports_whether_anything_changed_and_forget_means_unknown():
    loaded = LoadedModels()
    assert loaded.replace("a", ["x"]) is True and loaded.replace("a", ["x"]) is False
    assert loaded.forget("a") is True and loaded.forget("a") is False
    assert not loaded.known("a")


def test_note_used_only_applies_to_tracked_upstreams():
    loaded = LoadedModels()
    loaded.note_used("a", "x")
    assert not loaded.known("a")
    loaded.replace("a", [])
    loaded.note_used("a", "x")
    assert loaded.is_loaded("a", "x")


# ------------------------------------------------------------------ routing


async def test_without_any_information_members_share_the_load(env):
    await send(env, 10)
    if env.runtime.config.routers["r"].tiers[0].select == "round_robin":
        assert len(env.one.requests) == len(env.two.requests) == 5


async def test_the_member_with_the_model_loaded_gets_the_traffic(env):
    env.two.loaded = ["llama3:8b"]
    await env.runtime.loaded_poller.poll_once("o1")
    await env.runtime.loaded_poller.poll_once("o2")
    await send(env)
    assert len(env.two.requests) == 6 and env.one.requests == []


async def test_a_busy_loaded_member_does_not_block_the_other(env):
    env.two.loaded = ["llama3:8b"]
    await env.runtime.loaded_poller.poll_once("o1")
    await env.runtime.loaded_poller.poll_once("o2")
    scheduler = env.runtime.scheduler
    scheduler.in_flight["o2"] = env.runtime.upstreams["o2"].max_concurrent  # no free slot
    await send(env, 3)
    assert len(env.one.requests) == 3


async def test_a_failed_poll_means_unknown_and_prefers_nothing(env):
    env.two.loaded = ["llama3:8b"]
    await env.runtime.loaded_poller.poll_once("o2")
    env.two.ps_status = 500
    await env.runtime.loaded_poller.poll_once("o2")
    assert not env.runtime.loaded_models.known("o2")
    await send(env, 10)
    assert env.one.requests and env.two.requests


async def test_a_request_marks_its_model_as_loaded_straight_away(env):
    await env.runtime.loaded_poller.poll_once("o1")  # known, nothing loaded
    await env.runtime.loaded_poller.poll_once("o2")
    await send(env, 1)
    first = env.one if env.one.requests else env.two
    await send(env, 5)
    assert len(first.requests) == 6  # the burst did not scatter


async def test_select_first_keeps_its_order_whatever_is_loaded():
    async with fake_upstream() as one, fake_upstream() as two:
        app = create_service_app(parse_config(config(one.url, two.url, "first")))
        runtime = app.state.runtime
        two.loaded = ["llama3:8b"]
        await runtime.loaded_poller.poll_once("o2")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://s"
        ) as client:
            for _ in range(3):
                await client.post("/v1/chat/completions", json=BODY)
        assert len(one.requests) == 3 and two.requests == []
        await runtime.aclose()


async def test_dry_run_and_status_show_what_is_loaded(env):
    env.two.loaded = ["llama3:8b"]
    await env.runtime.loaded_poller.poll_once("o1")
    await env.runtime.loaded_poller.poll_once("o2")
    assert env.runtime.upstream_view("o2")["loaded"] == ["llama3:8b"]
    assert env.runtime.upstream_view("o1")["loaded"] == []
    from attorouter.core.context import Assessment
    from attorouter.core.explain import explain_route

    result = explain_route(env.runtime, env.runtime.groups["llama"], Assessment(output=1))
    members = {m["upstream"]: m["loaded"] for m in result["tiers"][0]["members"]}
    assert members == {"o1": False, "o2": True}
    assert "preferring" in result["outcome"] and "o2" in result["outcome"]


async def test_the_background_poll_keeps_the_snapshot_fresh():
    import asyncio

    async with fake_upstream() as one, fake_upstream() as two:
        text = config(one.url, two.url, "round_robin").replace(
            "loaded_poll: 0", "loaded_poll: 50ms"
        )
        app = create_service_app(parse_config(text))
        runtime = app.state.runtime
        two.loaded = ["llama3:8b"]
        runtime.start()
        try:
            for _ in range(100):
                if runtime.loaded_models.is_loaded("o2", "llama3:8b"):
                    break
                await asyncio.sleep(0.02)
            assert runtime.loaded_models.is_loaded("o2", "llama3:8b")
            two.loaded = []  # unloaded behind our back: the next poll notices
            for _ in range(100):
                if not runtime.loaded_models.is_loaded("o2", "llama3:8b"):
                    break
                await asyncio.sleep(0.02)
            assert not runtime.loaded_models.is_loaded("o2", "llama3:8b")
        finally:
            await runtime.aclose()


def test_loaded_poll_is_only_for_ollama_upstreams():
    from attorouter.config import ConfigError

    text = """
upstreams:
  - { name: a, type: openai, base_url: "http://x/v1", max_concurrent: 1, loaded_poll: 5s }
"""
    with pytest.raises(ConfigError, match="loaded_poll only applies to type: ollama"):
        parse_config(text)


async def test_ollama_models_are_listed_with_their_windows_where_reported(env):
    env.two.loaded = ["llama3:8b", "qwen:7b"]
    env.two.ps_windows = {"llama3:8b": 16384}
    await env.runtime.loaded_poller.poll_once("o2")
    assert env.runtime.upstream_view("o2")["loaded_models"] == [
        {
            "model": "llama3:8b",
            "context": 16384,
            "total": 16384,
            "max_input": 15360,
            "max_input_calculated": True,
        },
        {
            "model": "qwen:7b",
            "context": None,
            "total": None,
            "max_input": None,
            "max_input_calculated": False,
        },
    ]
    assert env.runtime.upstream_view("o2")["loaded"] == ["llama3:8b", "qwen:7b"]
