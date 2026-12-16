import asyncio
import random

import pytest

from attorouter.config import parse_config
from attorouter.core.context import Assessment
from attorouter.core.errors import ProxyError
from attorouter.core.scheduler import Scheduler


def build(
    tiers: str, *, queue: str = "{ max_wait: 2s }", up_extra: dict | None = None, members=None
):
    """Four upstreams A-D (1 slot each unless overridden); one router 'r'; groups 'g', 'h'."""
    up_extra = up_extra or {}
    ups = "\n".join(
        f"  - {{ name: {n}, type: openai, base_url: 'http://{n.lower()}.test/v1', "
        f"max_concurrent: {2 if n == 'D' else 1}"
        f"{', ' + up_extra[n] if n in up_extra else ''} }}"
        for n in "ABCD"
    )
    members = members or "[A, B, C, D]"
    text = f"""
upstreams:
{ups}
routers:
  r:
    queue: {queue}
    tiers:
{tiers}
models:
  - {{ name: g, router: r, members: {members} }}
  - {{ name: h, router: r, members: [B] }}
"""
    cfg = parse_config(text).config
    paused: set[str] = set()
    scheduler = Scheduler(cfg, lambda name: name not in paused, rng=random.Random(1))
    groups = {g.name: g for g in cfg.models}
    return scheduler, groups, paused


def submit(
    s, group, *, priority=10, owner="o", owner_limit=None, exclude=frozenset(), assessment=None
):
    return s.submit(
        group,
        owner=owner,
        owner_limit=owner_limit,
        priority=priority,
        assessment=assessment or Assessment(),
        exclude=exclude,
    )


def granted(waiter) -> str | None:
    f = waiter.future
    return f.result().target.upstream.name if f.done() and not f.exception() else None


FIRST_THEN = """
      - upstreams: [A]
      - upstreams: [B]
"""


async def test_slots_are_limited_and_released_in_order():
    s, g, _ = build(FIRST_THEN, members="[A]")
    w1 = submit(s, g["g"])
    w2 = submit(s, g["g"])
    assert granted(w1) == "A" and granted(w2) is None
    assert s.in_flight["A"] == 1 and s.queue_depth() == 1
    w1.future.result().release()
    assert granted(w2) == "A" and s.in_flight["A"] == 1
    w2.future.result().release()
    w2.future.result().release()  # idempotent
    assert s.in_flight["A"] == 0 and s.queue_depth() == 0


async def test_priority_order_then_fifo():
    s, g, _ = build(FIRST_THEN, members="[A]")
    first = submit(s, g["g"])
    low = submit(s, g["g"], priority=1)
    mid_a = submit(s, g["g"], priority=10)
    high = submit(s, g["g"], priority=100)
    mid_b = submit(s, g["g"], priority=10)
    order = []
    holder = first
    for _ in range(4):
        holder.future.result().release()  # free the slot, then see who was handed it
        holder = next(w for w in (low, mid_a, high, mid_b) if granted(w) and w not in order)
        order.append(holder)
    assert order == [high, mid_a, mid_b, low]


async def test_no_head_of_line_blocking_between_groups():
    s, g, _ = build(FIRST_THEN, members="[A]")
    hog = submit(s, g["g"])  # takes A
    blocked_high = submit(s, g["g"], priority=100)  # wants A, which is full
    low_elsewhere = submit(s, g["h"], priority=1)  # group h only has B, which is free
    assert granted(hog) == "A"
    assert granted(blocked_high) is None
    assert granted(low_elsewhere) == "B"


async def test_busy_tier_waits_by_default_and_never_spills():
    s, g, _ = build(FIRST_THEN, members="[A, B]")
    submit(s, g["g"])
    w = submit(s, g["g"])
    await asyncio.sleep(0.05)
    assert granted(w) is None  # B is free but the tier rule says wait for A


async def test_fall_through_busy_spills_immediately_or_after_busy_wait():
    spill = """
      - { upstreams: [A], fall_through: [unavailable, busy] }
      - upstreams: [B]
"""
    s, g, _ = build(spill, members="[A, B]")
    submit(s, g["g"])
    assert granted(submit(s, g["g"])) == "B"

    delayed = """
      - { upstreams: [A], fall_through: [unavailable, busy], busy_wait: 100ms }
      - upstreams: [B]
"""
    s, g, _ = build(delayed, members="[A, B]")
    submit(s, g["g"])
    w = submit(s, g["g"])
    assert granted(w) is None
    await asyncio.sleep(0.03)
    assert granted(w) is None  # still inside busy_wait
    await asyncio.wait_for(asyncio.shield(w.future), 1)
    assert granted(w) == "B"


async def test_busy_wait_still_prefers_a_slot_that_frees_up_in_time():
    delayed = """
      - { upstreams: [A], fall_through: [unavailable, busy], busy_wait: 500ms }
      - upstreams: [B]
"""
    s, g, _ = build(delayed, members="[A, B]")
    hog = submit(s, g["g"])
    w = submit(s, g["g"])
    hog.future.result().release()
    assert granted(w) == "A"


async def test_unavailable_tier_falls_to_the_next_one_and_recovery_requeues():
    s, g, paused = build(FIRST_THEN, members="[A, B]")
    paused.add("A")
    assert granted(submit(s, g["g"])) == "B"
    paused.add("B")
    w = submit(s, g["g"])
    assert granted(w) is None and w.reason == "unavailable"
    paused.discard("A")
    s.dispatch()  # what a health/pause change triggers
    assert granted(w) == "A"


async def test_all_unavailable_times_out_with_503_no_available_upstream():
    s, g, paused = build(FIRST_THEN, queue="{ max_wait: 100ms }", members="[A, B]")
    paused.update("AB")
    w = submit(s, g["g"])
    with pytest.raises(ProxyError) as exc:
        await s.acquire(w)
    assert exc.value.status == 503 and exc.value.code == "no_available_upstream"
    assert exc.value.headers["retry-after"]
    assert s.queue_depth() == 0


async def test_max_wait_of_zero_waits_until_a_member_returns():
    """0 (the default) means: wait for the client or a free member, never 503 on our own."""
    s, g, paused = build(FIRST_THEN, queue="{ max_wait: 0s, max_depth: 5 }", members="[A]")
    paused.add("A")
    w = submit(s, g["g"])
    task = asyncio.ensure_future(s.acquire(w))
    await asyncio.sleep(0.15)  # longer than the old default tests' 100ms timeout
    assert not task.done() and s.queue_depth() == 1
    paused.discard("A")
    s.dispatch()
    assert (await task).target.upstream.name == "A"
    assert (
        parse_config(
            "upstreams:\n  - { name: A, type: openai, base_url: 'http://a/v1', max_concurrent: 1 }\n"
            "routers:\n  r: { tiers: [ { upstreams: [A] } ] }\n"
            "models:\n  - { name: g, router: r, members: [A] }\n"
        )
        .config.routers["r"]
        .queue.max_wait
        == 0.0
    )


async def test_busy_timeout_is_queue_timeout_and_full_queue_is_429():
    s, g, _ = build(FIRST_THEN, queue="{ max_wait: 100ms, max_depth: 1 }", members="[A]")
    submit(s, g["g"])
    waiting = submit(s, g["g"])
    with pytest.raises(ProxyError) as full:
        submit(s, g["g"])
    assert full.value.status == 429 and full.value.code == "queue_full"
    with pytest.raises(ProxyError) as late:
        await s.acquire(waiting)
    assert late.value.status == 503 and late.value.code == "queue_timeout"


async def test_cancelled_waiters_leave_the_queue_and_granted_ones_give_the_slot_back():
    s, g, _ = build(FIRST_THEN, members="[A]")
    hog = submit(s, g["g"])
    w = submit(s, g["g"])
    task = asyncio.ensure_future(s.acquire(w))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert s.queue_depth() == 0
    hog.future.result().release()
    assert s.in_flight["A"] == 0  # nobody was left to take it

    granted_w = submit(s, g["g"])
    assert granted(granted_w) == "A"
    s.cancel(granted_w)  # e.g. the client vanished just as it was granted
    assert s.in_flight["A"] == 0


async def test_select_first_random_round_robin_least_busy():
    tier = lambda select: f"      - {{ upstreams: [A, B, C], select: {select} }}\n"  # noqa: E731

    s, g, _ = build(tier("first"), members="[A, B, C]")
    assert granted(submit(s, g["g"])) == "A"
    assert granted(submit(s, g["g"])) == "B"  # A is full, next free in list order

    s, g, _ = build(tier("random"), members="[A, B, C]")
    seen = set()
    for _ in range(30):
        w = submit(s, g["g"])
        seen.add(granted(w))
        w.future.result().release()
    assert seen == {"A", "B", "C"}

    s, g, _ = build(tier("round_robin"), members="[A, B, C]")
    picks = []
    for _ in range(6):
        w = submit(s, g["g"])
        picks.append(granted(w))
        w.future.result().release()
    assert picks == ["A", "B", "C", "A", "B", "C"]

    # D has 2 slots: one in flight is 50% busy, while an idle A is 0%.
    s, g, _ = build("      - { upstreams: [D, A], select: least_busy }\n", members="[A, D]")
    first = granted(submit(s, g["g"]))
    second = granted(submit(s, g["g"]))
    assert {first, second} == {"A", "D"}


async def test_key_concurrency_limit_holds_requests_back_without_blocking_others():
    s, g, _ = build("      - { upstreams: [D], select: first }\n", members="[D]")
    one = submit(s, g["g"], owner="batch", owner_limit=1)
    two = submit(s, g["g"], owner="batch", owner_limit=1)
    other = submit(s, g["g"], owner="kitchen")
    assert granted(one) == "D" and granted(two) is None and granted(other) == "D"
    assert two.reason == "key_limit"
    one.future.result().release()
    assert granted(two) == "D"


async def test_excluded_upstreams_are_skipped():
    s, g, _ = build("      - { upstreams: [A, B] }\n", members="[A, B]")
    assert granted(submit(s, g["g"], exclude=frozenset({"A"}))) == "B"


async def test_context_fit_filters_members_and_reports_it():
    tiers = FIRST_THEN
    s, g, _ = build(tiers, members="[{ upstream: A, context: 1000 }, B]")
    assessment = Assessment(needs={"A": 5000}, too_small={"A": (1000, 5000)})
    assert granted(submit(s, g["g"], assessment=assessment)) == "B"
    assert assessment.skipped_notes() == ["A (input 1000 < ~5000 needed)"]
    small = Assessment(needs={"A": 500})
    assert granted(submit(s, g["g"], assessment=small)) == "A"


async def test_retryable_ignores_load_but_respects_exclusions_and_fit():
    s, g, _ = build(FIRST_THEN, members="[{ upstream: A, context: 100 }, B]")
    fits = Assessment()
    assert s.retryable(g["g"], frozenset({"A"}), fits)
    assert not s.retryable(g["g"], frozenset({"A", "B"}), fits)
    too_small = Assessment(needs={"A": 500}, too_small={"A": (100, 500)})
    assert not s.retryable(g["g"], frozenset({"B"}), too_small)
