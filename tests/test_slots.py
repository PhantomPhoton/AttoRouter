"""llama.cpp slot pinning: a session keeps the slot that holds its prompt cache."""

import httpx
import pytest

from attorouter.config import ConfigError, parse_config, warnings_for
from attorouter.core.slots import SlotAllocator
from attorouter.service import create_service_app

from .support import OPEN_KEY, fake_upstream

# ------------------------------------------------------------------ allocator


def test_a_session_gets_its_own_slot_back():
    slots = SlotAllocator()
    a, _ = slots.acquire("u", 3, "s1")
    slots.release("u", a)
    b, _ = slots.acquire("u", 3, "s2")
    slots.release("u", b)
    assert a != b
    again, reused = slots.acquire("u", 3, "s1")
    assert again == a and reused is True


def test_new_sessions_take_unowned_slots_before_evicting_anyone():
    slots = SlotAllocator()
    taken = []
    for session in ("s1", "s2", "s3"):
        slot, reused = slots.acquire("u", 3, session)
        slots.release("u", slot)
        taken.append(slot)
        assert reused is False
    assert sorted(taken) == [0, 1, 2]
    slot, _ = slots.acquire("u", 3, "s4")  # all owned now: least recently used goes
    assert slot == taken[0]


def test_concurrent_requests_never_share_a_slot():
    slots = SlotAllocator()
    got = [slots.acquire("u", 2, "same")[0], slots.acquire("u", 2, "same")[0]]
    assert sorted(got) == [0, 1]
    assert slots.acquire("u", 2, "same") == (None, False)  # none left: let the server choose
    slots.release("u", got[0])
    assert slots.acquire("u", 2, "other")[0] == got[0]


def test_anonymous_requests_do_not_evict_a_sessions_cache_while_a_slot_is_unowned():
    slots = SlotAllocator()
    mine, _ = slots.acquire("u", 2, "s1")
    slots.release("u", mine)
    anon, _ = slots.acquire("u", 2, None)
    assert anon != mine
    slots.release("u", anon)
    again, reused = slots.acquire("u", 2, "s1")
    assert again == mine and reused


def test_a_changed_slot_count_starts_fresh_but_keeps_busy_slots_busy():
    slots = SlotAllocator()
    held, _ = slots.acquire("u", 4, "s1")
    other, _ = slots.acquire("u", 2, "s2")
    assert other != held or held >= 2


# ------------------------------------------------------------------ config


def test_slot_pinning_is_only_for_openai_style_upstreams():
    text = """
upstreams:
  - { name: a, type: ollama, base_url: "http://x", max_concurrent: 2, slot_pinning: true }
"""
    with pytest.raises(ConfigError, match="slot_pinning only applies to type: openai"):
        parse_config(text)


def test_a_single_slot_gets_a_warning():
    text = """
upstreams:
  - { name: a, type: openai, base_url: "http://x/v1", max_concurrent: 1, slot_pinning: true }
"""
    assert any("slot_pinning" in w for w in warnings_for(parse_config(text).config))


# ------------------------------------------------------------------ over HTTP


def config(url: str) -> str:
    return (
        f"""
upstreams:
  - {{ name: cpp, type: openai, base_url: "{url}/v1", max_concurrent: 3, slot_pinning: true, health: {{ probe: none }} }}
  - {{ name: plain, type: openai, base_url: "{url}/v1", max_concurrent: 3, health: {{ probe: none }} }}
routers:
  pin: {{ tiers: [ {{ upstreams: [cpp] }} ] }}
  nopin: {{ tiers: [ {{ upstreams: [plain] }} ] }}
models:
  - {{ name: llama, router: pin, members: [ {{ upstream: cpp, model: m }} ] }}
  - {{ name: other, router: nopin, members: [ {{ upstream: plain, model: m }} ] }}
"""
        + OPEN_KEY
    )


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


async def ask(env, session, model="llama", **extra):
    body = {"model": model, "messages": [{"role": "user", "content": "hi"}], **extra}
    r = await env.client.post("/v1/chat/completions", json=body, headers={"x-session-id": session})
    assert r.status_code == 200
    return env.fake.last["body"]


async def test_each_session_keeps_its_slot_across_turns(env):
    seen = {}
    for session in ("s1", "s2", "s1", "s3", "s2", "s1"):
        body = await ask(env, session)
        assert body["cache_prompt"] is True
        assert seen.setdefault(session, body["id_slot"]) == body["id_slot"]
    assert sorted(seen.values()) == [0, 1, 2]


async def test_a_client_supplied_id_slot_is_respected(env):
    assert (await ask(env, "s1", id_slot=2))["id_slot"] == 2


async def test_upstreams_without_slot_pinning_see_no_extra_fields(env):
    body = await ask(env, "s1", model="other")
    assert "id_slot" not in body and "cache_prompt" not in body


async def test_embeddings_and_other_endpoints_are_left_alone(env):
    await env.client.post("/v1/embeddings", json={"model": "llama", "input": "x"})
    assert "id_slot" not in env.fake.last["body"]


async def test_the_slot_is_freed_when_the_request_ends(env):
    for _ in range(5):
        await ask(env, "s1")
    assert env.app.state.runtime.scheduler.slots._state["cpp"].busy == set()
