import asyncio
import random
import time

from attorouter.config import parse_config
from attorouter.config.schema import SessionAffinity
from attorouter.core.affinity import SessionPins
from attorouter.core.context import Assessment
from attorouter.core.scheduler import Scheduler
from attorouter.proxy.session import conversation_fingerprint, session_id


def build(affinity: str = "{ enabled: true, busy_wait: 150ms }", tiers: str | None = None):
    tiers = tiers or "      - { upstreams: [A, B, C], select: round_robin }"
    text = f"""
upstreams:
  - {{ name: A, type: openai, base_url: 'http://a.test/v1', max_concurrent: 1 }}
  - {{ name: B, type: openai, base_url: 'http://b.test/v1', max_concurrent: 1 }}
  - {{ name: C, type: openai, base_url: 'http://c.test/v1', max_concurrent: 1 }}
routers:
  r:
    session_affinity: {affinity}
    tiers:
{tiers}
models:
  - {{ name: g, router: r, members: [A, B, C] }}
"""
    cfg = parse_config(text).config
    clock = {"now": 0.0}
    scheduler = Scheduler(
        cfg, lambda n: True, rng=random.Random(1), clock=lambda: time.monotonic() + clock["now"]
    )
    return scheduler, {g.name: g for g in cfg.models}, clock


def go(s, group, session, owner="o"):
    return s.submit(
        group,
        owner=owner,
        owner_limit=None,
        priority=10,
        assessment=Assessment(),
        exclude=frozenset(),
        session=session,
    )


def name_of(waiter):
    f = waiter.future
    return f.result().target.upstream.name if f.done() and not f.exception() else None


async def test_session_sticks_to_its_member_when_free():
    s, g, _ = build()
    first = go(s, g["g"], "s1")
    pinned = name_of(first)
    first.future.result().release()
    for _ in range(4):  # round robin would move on; the pin keeps it here
        w = go(s, g["g"], "s1")
        assert name_of(w) == pinned and w.future.result().affinity
        w.future.result().release()


async def test_without_a_session_or_with_it_disabled_nothing_is_pinned():
    s, g, _ = build()
    w = go(s, g["g"], None)
    assert name_of(w) is not None and not w.future.result().affinity
    assert len(s.pins) == 0
    s2, g2, _ = build("{ enabled: false }")
    w = go(s2, g2["g"], "s1")
    assert not w.future.result().affinity and len(s2.pins) == 0


async def test_different_sessions_spread_normally():
    s, g, _ = build()
    names = {name_of(go(s, g["g"], f"s{i}")) for i in range(3)}
    assert names == {"A", "B", "C"}


async def test_busy_pinned_member_is_waited_for_then_given_up_on():
    s, g, _ = build()
    holder = go(s, g["g"], "s1")
    pinned = name_of(holder)  # s1 is pinned to its member, which is now busy
    waiter = go(s, g["g"], "s1")
    assert name_of(waiter) is None and waiter.reason == "busy"  # others are free, yet it holds
    holder.future.result().release()
    await asyncio.sleep(0)
    assert name_of(waiter) == pinned  # got its own member back
    waiter.future.result().release()

    held = go(s, g["g"], "s1")  # busy again, and this time it never frees up in time
    late = go(s, g["g"], "s1")
    assert name_of(late) is None
    await asyncio.sleep(0.25)
    other = name_of(late)
    assert other is not None and other != pinned  # busy_wait expired: used another member
    held.future.result().release()
    late.future.result().release()


async def test_repin_follows_where_the_session_was_last_served():
    s, g, _ = build()
    a = go(s, g["g"], "s1")
    first = name_of(a)
    other = go(s, g["g"], "s2")  # s2 lands somewhere else
    a.future.result().release()
    # force s1 elsewhere by making its member busy and waiting out busy_wait
    blocker = go(s, g["g"], "s1")
    moved = go(s, g["g"], "s1")
    await asyncio.sleep(0.25)
    new = name_of(moved)
    assert new != first
    moved.future.result().release()
    follow = go(s, g["g"], "s1")
    assert name_of(follow) == new  # repinned to the member that actually served it
    for w in (blocker, other, follow):
        w.future.result().release()


async def test_repin_false_keeps_the_original_pin():
    s, g, _ = build("{ enabled: true, busy_wait: 100ms, repin: false }")
    a = go(s, g["g"], "s1")
    first = name_of(a)
    blocker = go(s, g["g"], "s1")  # holds first's member? it waits instead; use a held lease
    await asyncio.sleep(0)
    assert name_of(blocker) is None
    await asyncio.sleep(0.2)
    moved = name_of(blocker)
    assert moved != first
    blocker.future.result().release()
    a.future.result().release()
    again = go(s, g["g"], "s1")
    assert name_of(again) == first  # the pin never moved


async def test_pin_expires_after_ttl():
    s, g, clock = build("{ enabled: true, ttl: 10s, busy_wait: 100ms }")
    first = name_of(w := go(s, g["g"], "s1"))
    w.future.result().release()
    clock["now"] = 11.0
    assert s.pins.get("r", "g", "s1", 10.0) is None
    # the next request is placed fresh (round robin continues past `first`)
    nxt = go(s, g["g"], "s1")
    assert not nxt.future.result().affinity
    assert name_of(nxt) != first


async def test_pin_to_a_lower_tier_is_ignored_while_the_higher_tier_has_room():
    tiers = "      - { upstreams: [A] }\n      - { upstreams: [B] }"
    s, g, _ = build(tiers=tiers)
    s.pins.put("r", "g", "s1", "B")
    w = go(s, g["g"], "s1")
    assert name_of(w) == "A"  # tiers decide first; affinity only breaks ties inside one


def test_pins_are_bounded_and_forget_least_recently_used():
    pins = SessionPins(max_entries=2)
    pins.put("r", "g", "1", "A")
    pins.put("r", "g", "2", "B")
    pins.put("r", "g", "3", "C")
    assert pins.get("r", "g", "1", 100) is None and pins.get("r", "g", "3", 100) == "C"


# ---------------------------------------------------------------- identity


def spec(keys=None, scope="per_key"):
    return SessionAffinity(
        enabled=True, keys=keys or ["header:X-Session-Id", "conversation"], scope=scope
    )


CONVO = {
    "messages": [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "more"},
    ]
}


def test_conversation_fingerprint_is_stable_across_turns_and_protocols():
    short = {"messages": CONVO["messages"][:2]}
    assert conversation_fingerprint("g", CONVO) == conversation_fingerprint("g", short)
    assert conversation_fingerprint("g", CONVO) != conversation_fingerprint("h", CONVO)
    anthropic = {"system": "be brief", "messages": [{"role": "user", "content": "hello"}]}
    assert conversation_fingerprint("g", anthropic) == conversation_fingerprint("g", CONVO)
    assert conversation_fingerprint("g", {"messages": []}) is None


def test_session_id_priority_scope_and_hashing():
    base = dict(body=CONVO, group="g", owner="kitchen")
    by_header = session_id(spec(), headers={"X-Session-Id": "abc"}, **base)
    by_convo = session_id(spec(), headers={}, **base)
    assert by_header and by_convo and by_header != by_convo
    assert "abc" not in by_header  # the raw id never leaves
    other_key = session_id(spec(), headers={"X-Session-Id": "abc"}, **{**base, "owner": "batch"})
    assert other_key != by_header
    shared = spec(scope="global")
    one = session_id(shared, headers={"X-Session-Id": "abc"}, **base)
    two = session_id(shared, headers={"X-Session-Id": "abc"}, **{**base, "owner": "batch"})
    assert one == two
    body_user = session_id(
        spec(["body:metadata.user_id"]),
        headers={},
        body={"metadata": {"user_id": "u1"}},
        group="g",
        owner="k",
    )
    assert body_user
    assert session_id(spec(["header:X-Nope"]), headers={}, **base) is None
