import asyncio

import httpx
import pytest

from attorouter.admin import create_admin_app
from attorouter.config import ConfigError, load_config, parse_config
from attorouter.config.writer import WriteError, set_upstream_paused
from attorouter.core import Runtime
from attorouter.core.context import Assessment
from attorouter.core.health import HealthMonitor, probe_request
from attorouter.core.metrics import Metrics
from attorouter.service import create_service_app

from .support import OPEN_KEY, fake_upstream, write_config


def upstreams_yaml(url: str, *, health: str = "", a_extra: str = "", b_extra: str = "") -> str:
    return (
        f"""
upstreams:
  - {{ name: a, type: ollama, base_url: "{url}", max_concurrent: 1, health: {{ {health} }}{a_extra} }}
  - {{ name: b, type: openai, base_url: "{url}/v1", max_concurrent: 1, health: {{ probe: none }}{b_extra} }}
routers:
  r:
    queue: {{ max_wait: 400ms }}
    tiers:
      - upstreams: [a]
      - upstreams: [b]
models:
  - {{ name: m, router: r, members: [a, b] }}
  - {{ name: only-a, router: r, members: [{{ upstream: a, model: boom-500 }}] }}
"""
        + OPEN_KEY
    )


def monitor_for(yaml_text: str, changes: list | None = None) -> HealthMonitor:
    cfg = parse_config(yaml_text).config
    return HealthMonitor(
        {u.name: u for u in cfg.upstreams},
        {},
        (lambda: changes.append(1)) if changes is not None else (lambda: None),
    )


def test_probe_results_are_counted_per_upstream():
    cfg = parse_config(upstreams_yaml("http://x", health="probe: auto")).config
    metrics = Metrics()
    m = HealthMonitor({u.name: u for u in cfg.upstreams}, {}, metrics=metrics)
    m.record_probe("a", True)
    m.record_probe("a", False, "probe timed out")
    m.record_probe("a", False, "probe timed out")
    text = metrics.render()
    assert 'attorouter_upstream_probes_total{result="ok",upstream="a"} 1' in text
    assert 'attorouter_upstream_probes_total{result="failed",upstream="a"} 2' in text


def test_probe_errors_name_the_url_and_exception():
    from attorouter.core.health import _probe_error

    limits = httpx.Timeout(connect=5.0, read=10.0, write=5.0, pool=5.0)
    msg = _probe_error("probe timed out", "http://box/api/tags", httpx.ConnectTimeout(""), limits)
    assert "ConnectTimeout" in msg and "http://box/api/tags" in msg
    assert "after connect=5.0s" in msg
    # empty httpx messages must not be the only clue
    assert "ConnectTimeout('')" not in msg


# ----------------------------------------------------------- state machine


def test_initial_states_depend_on_whether_the_upstream_is_probed():
    m = monitor_for(upstreams_yaml("http://x", health="probe: auto"))
    assert m.state("a") == "unknown" and m.state("b") == "healthy"


def test_first_probe_decides_an_unknown_upstream():
    m = monitor_for(upstreams_yaml("http://x", health="probe: auto"))
    m.record_probe("a", True)
    assert m.state("a") == "healthy"
    m = monitor_for(upstreams_yaml("http://x", health="probe: auto"))
    m.record_probe("a", False, "probe timed out")
    assert m.state("a") == "unhealthy" and m.health["a"].last_error == "probe timed out"


def test_hysteresis_needs_consecutive_failures_and_successes():
    changes: list = []
    m = monitor_for(
        upstreams_yaml(
            "http://x", health="probe: auto, failure_threshold: 3, recovery_threshold: 2"
        ),
        changes,
    )
    m.record_probe("a", True)
    changes.clear()
    m.record_probe("a", False, "e")
    m.record_probe("a", False, "e")
    m.record_probe("a", True)  # a success resets the streak
    m.record_probe("a", False, "e")
    m.record_probe("a", False, "e")
    assert m.state("a") == "healthy" and changes == []
    m.record_probe("a", False, "e")
    assert m.state("a") == "unhealthy" and len(changes) == 1
    m.record_probe("a", True)
    assert m.state("a") == "unhealthy"  # needs recovery_threshold in a row
    m.record_probe("a", False, "e")
    m.record_probe("a", True)
    assert m.state("a") == "unhealthy"
    m.record_probe("a", True)
    assert m.state("a") == "healthy" and len(changes) == 2


def test_passive_failures_demote_but_only_probes_promote():
    m = monitor_for(upstreams_yaml("http://x", health="probe: auto, failure_threshold: 2"))
    m.record_probe("a", True)
    m.record_request("a", False, "HTTP 500")
    m.record_request("a", True)  # a good request resets the streak
    m.record_request("a", False, "HTTP 500")
    assert m.state("a") == "healthy"
    m.record_request("a", False, "HTTP 500")
    assert m.state("a") == "unhealthy" and m.health["a"].last_error == "HTTP 500"
    m.record_request("a", True)
    assert m.state("a") == "unhealthy"


def test_reset_makes_an_upstream_prove_itself_again():
    m = monitor_for(upstreams_yaml("http://x", health="probe: auto"))
    m.record_probe("a", True)
    m.reset("a")
    assert m.state("a") == "unknown"
    m.reset("b")  # unprobed upstreams have nothing to prove
    assert m.state("b") == "healthy"


async def test_without_probes_an_unhealthy_upstream_is_retried_after_the_interval():
    m = monitor_for(
        upstreams_yaml("http://x", health="probe: none, interval: 50ms, failure_threshold: 2")
    )
    m.record_request("a", False, "x")
    m.record_request("a", False, "x")
    assert m.state("a") == "unhealthy"
    await asyncio.sleep(0.15)
    assert m.state("a") == "healthy"
    m.record_request("a", False, "x")  # one more failure trips it again straight away
    assert m.state("a") == "unhealthy"
    await m.stop()


async def test_a_reload_rearms_the_cool_down_when_probing_is_off():
    """``_stop_probe`` cancels the half-open timer; without re-arming, probe:none stays down."""
    text = upstreams_yaml("http://x", health="probe: none, interval: 50ms, failure_threshold: 2")
    m = monitor_for(text)
    m.record_request("a", False, "x")
    m.record_request("a", False, "x")
    assert m.state("a") == "unhealthy"
    # A settings change stops the (no-op) probe loop and used to drop the cool-down.
    cfg = parse_config(
        upstreams_yaml(
            "http://x",
            health="probe: none, interval: 50ms, failure_threshold: 2, recovery_threshold: 3",
        )
    ).config
    m.reconfigure({u.name: u for u in cfg.upstreams}, {})
    assert m.state("a") == "unhealthy"
    await asyncio.sleep(0.15)
    assert m.state("a") == "healthy"
    await m.stop()


def test_probe_urls_per_type_and_mode():
    cfg = parse_config(
        """
upstreams:
  - { name: o, type: openai, base_url: "http://o/v1", api_key: k, max_concurrent: 1 }
  - { name: l, type: ollama, base_url: "http://l:11434", max_concurrent: 1 }
  - { name: lm, type: ollama, base_url: "http://l:11434", max_concurrent: 1, health: { probe: models } }
  - { name: n, type: openai, base_url: "http://n/v1", max_concurrent: 1, health: { probe: none } }
  - { name: c, type: anthropic, api_key: k, max_concurrent: 1 }
  - { name: cm, type: anthropic, api_key: k, max_concurrent: 1, health: { probe: models } }
"""
    ).config
    ups = {u.name: u for u in cfg.upstreams}
    assert probe_request(ups["o"]) == ("http://o/v1/models", {"authorization": "Bearer k"})
    assert probe_request(ups["l"])[0] == "http://l:11434/api/tags"
    assert probe_request(ups["lm"])[0] == "http://l:11434/v1/models"
    assert probe_request(ups["n"]) is None
    for name in ("c", "cm"):
        url, headers = probe_request(ups[name])
        assert url == "https://api.anthropic.com/v1/models" and headers["x-api-key"] == "k"
        assert headers["anthropic-version"] == "2023-06-01"


# ------------------------------------------------------ real probing + HTTP


async def test_active_probes_gate_traffic_and_recovery_drains_the_queue():
    async with fake_upstream() as up:
        health = "probe: auto, interval: 50ms, failure_threshold: 2, recovery_threshold: 2"
        app = create_service_app(parse_config(upstreams_yaml(up.url, health=health)))
        rt: Runtime = app.state.runtime
        rt.start()
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://s"
            ) as c:
                await wait_for(lambda: rt.state_of("a") == "healthy")
                assert "/api/tags" in up.probes  # ollama's native endpoint

                up.probe_status = 503
                await wait_for(lambda: rt.state_of("a") == "unhealthy")
                assert rt.health.health["a"].last_error.startswith("probe got HTTP 503 from ")
                # tier 1 is down, so the request goes to tier 2
                r = await c.post("/v1/chat/completions", json={"model": "m", "messages": []})
                assert r.headers["x-attorouter-upstream"] == "b"
        finally:
            await rt.aclose()


async def test_recovery_dispatches_waiting_requests_without_any_new_event():
    async with fake_upstream() as up:
        up.probe_status = 503
        text = upstreams_yaml(
            up.url,
            health="probe: auto, interval: 50ms, failure_threshold: 1, recovery_threshold: 1",
        )
        text = text.replace("max_wait: 400ms", "max_wait: 5s").replace("boom-500", "ok-model")
        app = create_service_app(parse_config(text))
        rt = app.state.runtime
        rt.start()
        try:
            await wait_for(lambda: rt.state_of("a") == "unhealthy")
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://s"
            ) as c:
                waiting = asyncio.create_task(
                    c.post("/v1/chat/completions", json={"model": "only-a", "messages": []})
                )
                await asyncio.sleep(0.2)
                assert not waiting.done()
                up.probe_status = 200
                r = await asyncio.wait_for(waiting, 3)
                assert r.status_code == 200 and r.headers["x-attorouter-upstream"] == "a"
        finally:
            await rt.aclose()


async def test_real_request_failures_take_an_upstream_out_of_rotation():
    async with fake_upstream() as up:
        text = upstreams_yaml(up.url, health="probe: none, failure_threshold: 2, interval: 5s")
        app = create_service_app(parse_config(text))
        rt = app.state.runtime
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://s"
        ) as c:
            body = {"model": "only-a", "messages": []}  # always answers 500
            for _ in range(2):
                assert (await c.post("/v1/chat/completions", json=body)).status_code == 500
            assert rt.state_of("a") == "unhealthy"
            r = await c.post("/v1/chat/completions", json=body)
            assert r.status_code == 503 and r.json()["error"]["code"] == "no_available_upstream"
        await rt.aclose()


async def wait_for(predicate, within: float = 3.0) -> None:
    async with asyncio.timeout(within):
        while not predicate():  # noqa: ASYNC110
            await asyncio.sleep(0.02)


# --------------------------------------------------------- pause and reload


def runtime_for(text: str) -> Runtime:
    return Runtime(parse_config(text))


async def test_pause_blocks_new_work_drains_and_resume_requires_a_fresh_probe():
    text = upstreams_yaml("http://127.0.0.1:9", health="probe: auto")
    rt = runtime_for(text)
    rt.health.record_probe("a", True)
    group = rt.groups["m"]
    assert rt.state_of("a") == "healthy"

    lease = rt.scheduler.submit(
        group, owner="o", owner_limit=None, priority=1, assessment=Assessment()
    ).future.result()
    assert lease.target.upstream.name == "a"

    result = rt.apply_reload(
        parse_config(
            upstreams_yaml("http://127.0.0.1:9", health="probe: auto", a_extra=", paused: true")
        )
    )
    assert result.pause_changes == {"a": True} and result.needs_restart == []
    assert rt.state_of("a") == "draining"  # paused, but a request is still running
    lease.release()
    assert rt.state_of("a") == "paused"

    # new work goes to the next tier while paused
    other = rt.scheduler.submit(
        group, owner="o", owner_limit=None, priority=1, assessment=Assessment()
    )
    assert other.future.result().target.upstream.name == "b"
    other.future.result().release()

    result = rt.apply_reload(parse_config(text))
    assert result.pause_changes == {"a": False}
    assert rt.state_of("a") == "unknown"  # must pass a probe before taking work
    assert not rt.is_available("a")
    rt.health.record_probe("a", True)
    assert rt.state_of("a") == "healthy"
    await rt.aclose()


async def test_resuming_wakes_queued_requests():
    text = upstreams_yaml("http://127.0.0.1:9", health="probe: none", a_extra=", paused: true")
    rt = runtime_for(text)
    waiter = rt.scheduler.submit(
        rt.groups["only-a"], owner="o", owner_limit=None, priority=1, assessment=Assessment()
    )
    assert not waiter.future.done()
    rt.apply_reload(parse_config(upstreams_yaml("http://127.0.0.1:9", health="probe: none")))
    assert waiter.future.done() and waiter.future.result().target.upstream.name == "a"
    await rt.aclose()


async def test_listener_and_stats_changes_are_reported_as_needing_a_restart():
    text = upstreams_yaml("http://x", health="probe: none")
    rt = runtime_for(text)
    changed = (
        "server: { port: 4999 }\nstats: { tiers: [ { bucket: 2h, retention: 3d } ] }\nadmin: { port: 4998 }\n"
        + text
    )
    result = rt.apply_reload(parse_config(changed))
    assert result.needs_restart == ["server", "stats", "admin"] and result.applied == []
    assert rt.config.server.port != 4999  # the running values did not move
    await rt.aclose()


async def test_file_reload_rejects_bad_configs_and_keeps_the_running_one(tmp_path):
    directory = write_config(tmp_path / "config", upstreams_yaml("http://x", health="probe: none"))
    rt = Runtime(load_config(directory))
    (directory / "upstreams.yaml").write_text("upstreams: [")
    with pytest.raises(ConfigError, match=r"upstreams.yaml: invalid YAML"):
        rt.reload_from_file()
    assert rt.state_of("a") == "healthy"
    with pytest.raises(ConfigError, match="not loaded from a directory"):
        Runtime(parse_config(upstreams_yaml("http://x"))).reload_from_file()
    await rt.aclose()


async def test_the_file_watcher_applies_pause_flips_made_by_hand(tmp_path):
    directory = write_config(tmp_path / "config", upstreams_yaml("http://x", health="probe: none"))
    rt = Runtime(load_config(directory))
    rt.start()
    try:
        await asyncio.sleep(0.3)  # let the watcher settle
        write_config(
            directory, upstreams_yaml("http://x", health="probe: none", a_extra=", paused: true")
        )
        await wait_for(lambda: rt.state_of("a") == "paused", within=5)
        (directory / "upstreams.yaml").write_text(
            "upstreams: ["
        )  # a broken edit must not take anything down
        await wait_for(lambda: bool(rt.last_reload_problems), within=5)
        assert rt.state_of("a") == "paused"
    finally:
        await rt.aclose()


# ------------------------------------------------------------ config writer

COMMENTED = """\
# my home lab
upstreams:
  - name: a   # the 4090
    type: openai
    base_url: "http://a.lan/v1"
    max_concurrent: 1
  - name: b
    type: openai
    base_url: 'http://b.lan/v1'   # quoted on purpose
    max_concurrent: 2
    paused: true
routers: { r: { tiers: [ { upstreams: [a, b] } ] } }
models:
  - { name: m, router: r, members: [a, b] }
"""


def split_commented(directory):
    """COMMENTED as files: upstreams.yaml keeps the human's text verbatim."""
    upstreams, rest = COMMENTED.split("routers:", 1)
    write_config(directory, "routers:" + rest)
    (directory / "upstreams.yaml").write_text(upstreams)
    return directory


def test_writer_edits_one_flag_and_keeps_comments_and_quotes(tmp_path):
    directory = split_commented(tmp_path / "config")
    path = directory / "upstreams.yaml"
    path.chmod(0o640)
    set_upstream_paused(path, "a", True)
    set_upstream_paused(path, "b", False)
    text = path.read_text()
    assert "# my home lab" in text and "# the 4090" in text and "# quoted on purpose" in text
    assert "'http://b.lan/v1'" in text and '"http://a.lan/v1"' in text
    cfg = load_config(directory).config
    assert [u.paused for u in cfg.upstreams] == [True, False]
    assert path.stat().st_mode & 0o777 == 0o640
    assert not [p.name for p in directory.iterdir() if p.name.startswith(".")]  # no temp files


def test_writer_refuses_unknown_upstreams(tmp_path):
    path = split_commented(tmp_path / "config") / "upstreams.yaml"
    before = path.read_text()
    with pytest.raises(WriteError, match="not found"):
        set_upstream_paused(path, "zzz", True)
    assert path.read_text() == before


# ---------------------------------------------------------------- admin API


def admin_client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://localhost:4001",
        headers={"host": "localhost:4001"},
    )


async def test_admin_lists_upstream_states(tmp_path):
    rt = runtime_for(upstreams_yaml("http://x", health="probe: auto", a_extra=", paused: true"))
    async with admin_client(create_admin_app(rt.loaded, rt)) as c:
        listing = (await c.get("/admin/upstreams")).json()
        a = next(u for u in listing if u["name"] == "a")
        assert a["state"] == "paused" and a["paused"] and a["health"] == "unknown"
        state = (await c.get("/admin/state")).json()
        assert state["queue_depth"] == 0 and state["upstreams"][0]["name"] == "a"
    await rt.aclose()


async def test_admin_pause_is_forbidden_unless_config_editing_is_enabled(tmp_path):
    directory = write_config(tmp_path / "config", upstreams_yaml("http://x", health="probe: none"))
    path = directory / "upstreams.yaml"
    rt = Runtime(load_config(directory))
    async with admin_client(create_admin_app(rt.loaded, rt)) as c:
        r = await c.post("/admin/upstreams/a/pause")
        assert r.status_code == 403
        assert "paused: true" in r.json()["hint"] and "'a'" in r.json()["hint"]
    assert "paused" not in path.read_text().split("probe: none }")[0]
    assert rt.state_of("a") == "healthy"
    await rt.aclose()


async def test_admin_pause_and_resume_edit_the_file_and_apply_immediately(tmp_path):
    directory = write_config(
        tmp_path / "config",
        upstreams_yaml("http://x", health="probe: none") + "admin: { allow_config_edit: true }\n",
    )
    rt = Runtime(load_config(directory))
    async with admin_client(create_admin_app(rt.loaded, rt)) as c:
        r = await c.post("/admin/upstreams/a/pause")
        assert r.status_code == 200 and r.json()["state"] == "paused"
        assert load_config(directory).config.upstreams[0].paused is True
        assert rt.state_of("a") == "paused"

        r = await c.post("/admin/upstreams/a/resume")
        assert r.status_code == 200 and r.json()["paused"] is False
        assert load_config(directory).config.upstreams[0].paused is False

        assert (await c.post("/admin/upstreams/nope/pause")).status_code == 404
        # cross-origin browsers can't trigger it
        evil = await c.post("/admin/upstreams/a/pause", headers={"origin": "http://evil.example"})
        assert evil.status_code == 403
    await rt.aclose()
