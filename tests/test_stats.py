import json

import pytest

from attorouter.core.stats import StatsStore

HOUR = 3600
DAY = 24 * HOUR
WEEK = 7 * DAY
T0 = 1_765_688_400  # an hour boundary


class Clock:
    def __init__(self, now: float = T0 + 10):
        self.now = now

    def __call__(self) -> float:
        return self.now


def store(path=None, *, tiers=((HOUR, 30 * DAY),), clock=None) -> StatsStore:
    return StatsStore(tiers=tiers, path=path, clock=clock or Clock())


def req(prompt=0, completion=0, **extra):
    return {"requests": 1, "prompt_tokens": prompt, "completion_tokens": completion, **extra}


def buckets(raw, tier=0):
    return raw["tiers"][tier]["buckets"]


def test_requests_are_bucketed_and_rolled_up_per_dimension():
    s = store()
    s.record_request(key="kitchen", group="llama", router="r", counters=req(10, 5), when=T0 + 5)
    s.record_request(key="kitchen", group="llama", router="r", counters=req(1, 1), when=T0 + 60)
    s.record_request(
        key="batch", group="llama", router="r", counters=req(100, 0), when=T0 + HOUR + 1
    )
    s.record("upstream", "gpu", req(10, 5), when=T0 + 5)

    series = s.series("key", "total_tokens", start=T0, end=T0 + HOUR)
    assert series["times"] == [T0, T0 + HOUR]
    assert series["series"] == {"kitchen": [17, 0], "batch": [0, 100]}
    assert series["totals"] == {"kitchen": 17, "batch": 100}
    assert s.series("group", "requests", T0, T0 + HOUR)["series"]["llama"] == [2, 1]
    assert s.series("upstream", "completion_tokens", T0, T0)["series"] == {"gpu": [5]}


def test_unknown_dimension_or_metric_is_rejected():
    with pytest.raises(ValueError):
        store().series("nope", "requests")
    with pytest.raises(ValueError):
        store().series("key", "nope")


def test_retention_drops_old_buckets():
    clock = Clock(T0 + 10)
    s = store(tiers=[(HOUR, 2 * HOUR)], clock=clock)
    s.record("key", "a", req(1), when=T0)
    clock.now = T0 + 10 * HOUR
    s.record("key", "b", req(1), when=clock.now)
    assert [b["t"] for b in buckets(s.raw())] == [T0 + 10 * HOUR]


def test_flush_and_reload_survive_a_restart(tmp_path):
    path = tmp_path / "state" / "stats.json"
    s = store(path)
    s.record_request(key="k", group="g", router="r", counters=req(3, 4, cached_tokens=2))
    assert s.flush() and not s.dirty
    data = json.loads(path.read_text())
    assert data["version"] == 2 and data["tiers"][0]["bucket_seconds"] == HOUR
    assert data["tiers"][0]["buckets"][0]["key"]["k"]["prompt_tokens"] == 3
    assert [p.name for p in path.parent.iterdir()] == ["stats.json"]  # no temp files

    again = store(path)
    assert again.series("key", "cached_tokens", T0, T0)["series"] == {"k": [2]}


def test_a_corrupt_file_is_moved_aside_and_a_fresh_one_started(tmp_path):
    path = tmp_path / "stats.json"
    path.write_text("{ not json")
    s = store(path)
    assert s.series("key", "requests")["series"] == {}
    assert [p.name for p in tmp_path.iterdir() if "corrupt" in p.name]
    assert not path.exists()


def test_memory_only_store_reports_it():
    s = store()
    assert not s.persistent and s.flush() is False
    assert s.series("key", "requests")["persistent"] is False


def test_series_never_reaches_back_further_than_retention():
    s = store(tiers=[(HOUR, 3 * HOUR)])
    s.record("key", "k", req(1), when=T0)
    series = s.series("key", "requests", start=T0 - 1000 * HOUR)
    assert len(series["times"]) <= 5
    assert series["series"]["k"][-1] == 1


# ------------------------------------------------------------------- tiers


def tiered(path=None, clock=None) -> StatsStore:
    return store(path, tiers=[(HOUR, 2 * DAY), (DAY, 30 * DAY)], clock=clock)


def test_every_request_is_counted_in_every_tier():
    s = tiered()
    s.record("key", "k", req(5), when=T0)
    s.record("key", "k", req(7), when=T0 + 3 * HOUR)
    raw = s.raw()
    assert [t["bucket_seconds"] for t in raw["tiers"]] == [HOUR, DAY]
    assert len(buckets(raw, 0)) == 2
    day = buckets(raw, 1)
    assert len(day) == 1 and day[0]["key"]["k"]["prompt_tokens"] == 12


def test_a_query_uses_the_finest_tier_that_reaches_back_far_enough():
    clock = Clock(T0 + 10)
    s = tiered(clock=clock)
    s.record("key", "k", req(1), when=T0)
    recent = s.series("key", "requests", start=clock.now - 6 * HOUR)
    assert recent["bucket_seconds"] == HOUR
    older = s.series("key", "requests", start=clock.now - 10 * DAY)
    assert older["bucket_seconds"] == DAY and sum(older["series"]["k"]) == 1
    everything = s.series("key", "requests")
    assert everything["bucket_seconds"] == DAY
    assert [t["bucket_seconds"] for t in everything["tiers"]] == [HOUR, DAY]


def test_a_tier_can_be_asked_for_by_bucket_size():
    s = tiered()
    s.record("key", "k", req(1), when=T0)
    assert s.series("key", "requests", bucket=DAY)["bucket_seconds"] == DAY
    with pytest.raises(ValueError, match="bucket must be one of"):
        s.series("key", "requests", bucket=5)


def test_the_fine_tier_forgets_sooner_than_the_coarse_one():
    clock = Clock(T0 + 10)
    s = tiered(clock=clock)
    s.record("key", "k", req(1), when=T0)
    clock.now = T0 + 5 * DAY
    raw = s.raw()
    assert buckets(raw, 0) == [] and len(buckets(raw, 1)) == 1
    assert s.series("key", "requests", start=T0 - DAY)["totals"] == {"k": 1}


def test_week_buckets_start_on_mondays():
    s = store(tiers=[(WEEK, 52 * WEEK)])
    s.record("key", "k", req(1), when=T0)
    (start,) = [b["t"] for b in buckets(s.raw())]
    import datetime

    assert datetime.datetime.fromtimestamp(start, datetime.UTC).weekday() == 0
    assert start <= T0 < start + WEEK


def test_tiers_round_trip_through_the_file(tmp_path):
    path = tmp_path / "stats.json"
    s = tiered(path)
    s.record("key", "k", req(4), when=T0)
    s.flush()
    again = tiered(path)
    assert again.series("key", "prompt_tokens", T0, T0)["totals"] == {"k": 4}
    assert again.series("key", "prompt_tokens", bucket=DAY)["totals"] == {"k": 4}
    assert [p.name for p in tmp_path.iterdir()] == ["stats.json"]  # nothing archived


def test_a_new_coarser_tier_is_built_from_the_saved_finer_one(tmp_path):
    path = tmp_path / "stats.json"
    s = store(path, tiers=[(HOUR, 30 * DAY)])
    s.record("key", "k", req(1), when=T0)
    s.record("key", "k", req(2), when=T0 - HOUR)
    s.flush()
    both = tiered(path)
    assert sum(both.series("key", "prompt_tokens", bucket=DAY)["series"]["k"]) == 3
    assert sum(both.series("key", "prompt_tokens", bucket=HOUR)["series"]["k"]) == 3
    assert [p.name for p in tmp_path.iterdir()] == ["stats.json"]


def test_dropping_a_tier_keeps_a_copy_of_the_old_file(tmp_path):
    path = tmp_path / "stats.json"
    s = tiered(path)
    s.record("key", "k", req(1), when=T0)
    s.flush()
    day_only = store(path, tiers=[(DAY, 30 * DAY)])
    assert day_only.series("key", "requests", bucket=DAY)["totals"] == {"k": 1}
    names = [p.name for p in tmp_path.iterdir()]
    assert any(n.startswith("stats.") and n != "stats.json" for n in names)


def test_an_unrelated_new_bucket_size_starts_empty_and_archives_the_old_file(tmp_path):
    path = tmp_path / "stats.json"
    s = store(path, tiers=[(HOUR, 30 * DAY)])
    s.record("key", "k", req(1), when=T0)
    s.flush()
    odd = store(path, tiers=[(7 * 60, 30 * DAY)])
    assert odd.series("key", "requests")["series"] == {}
    assert any(
        n.startswith("stats.") and n != "stats.json" for n in (p.name for p in tmp_path.iterdir())
    )


def test_a_version_1_file_is_read_as_a_single_tier(tmp_path):
    path = tmp_path / "stats.json"
    bucket = {"t": T0, "key": {"k": {"requests": 2, "prompt_tokens": 9}}}
    path.write_text(
        json.dumps({"version": 1, "bucket_seconds": HOUR, "updated": T0, "buckets": [bucket]})
    )
    s = tiered(path)
    assert s.series("key", "prompt_tokens", T0, T0, bucket=HOUR)["totals"] == {"k": 9}
    assert s.series("key", "prompt_tokens", bucket=DAY)["totals"] == {"k": 9}
