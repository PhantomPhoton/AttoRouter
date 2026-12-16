import httpx
import pytest

from attorouter.admin import create_admin_app
from attorouter.config import load_config, parse_config
from attorouter.config.writer import mask_secrets
from attorouter.core import Runtime
from attorouter.core.context import Assessment
from attorouter.core.errors import ProxyError
from attorouter.core.metrics import Metrics
from attorouter.security import verify_key
from attorouter.service import create_service_app

from .support import OPEN_KEY, fake_upstream, write_config

BASE = """
upstreams:
  - { name: a, type: openai, base_url: "http://a.test/v1", max_concurrent: 1, health: { probe: none } }
  - { name: b, type: openai, base_url: "http://b.test/v1", max_concurrent: 1, health: { probe: none } }
routers:
  r:
    queue: { max_wait: 300ms }
    tiers: [ { upstreams: [a, b] } ]
models:
  - { name: m, router: r, members: [a, b] }
"""


def runtime_for(text: str) -> Runtime:
    return Runtime(parse_config(text))


def submit(rt, model="m", **kw):
    return rt.scheduler.submit(
        rt.groups[model], owner="o", owner_limit=None, priority=1, assessment=Assessment(), **kw
    )


# ------------------------------------------------------------------ hot reload


async def test_new_upstreams_and_models_apply_live():
    rt = runtime_for(BASE)
    new = BASE.replace(
        "routers:",
        '  - { name: c, type: openai, base_url: "http://c.test/v1", max_concurrent: 2, health: { probe: none } }\nrouters:',
    ).replace("tiers: [ { upstreams: [a, b] } ]", "tiers: [ { upstreams: [a, b, c] } ]")
    new += "  - { name: only-c, router: r, members: [c] }\n"
    result = rt.apply_reload(parse_config(new))
    assert set(result.applied) == {"upstreams", "routers", "models"} and result.needs_restart == []
    assert "c" in rt.upstreams and "c" in rt.clients and "only-c" in rt.groups
    assert rt.state_of("c") == "healthy"
    waiter = submit(rt, "only-c")
    assert waiter.future.result().target.upstream.name == "c"
    await rt.aclose()


async def test_capacity_changes_unblock_queued_requests_and_state_carries_over():
    rt = runtime_for(BASE.replace("members: [a, b]", "members: [a]"))
    first = submit(rt)
    second = submit(rt)
    assert first.future.done() and not second.future.done()
    rt.health.record_request("a", False, "x")  # carries over below: still 1 failure counted
    rt.apply_reload(
        parse_config(
            BASE.replace("members: [a, b]", "members: [a]").replace(
                'a.test/v1", max_concurrent: 1', 'a.test/v1", max_concurrent: 2'
            )
        )
    )
    assert second.future.done()  # the extra slot took it immediately
    assert rt.scheduler.in_flight["a"] == 2
    assert rt.health.health["a"].consecutive_failures == 1
    await rt.aclose()


async def test_removed_upstream_with_a_request_in_flight_finishes_cleanly():
    rt = runtime_for(BASE)
    held = submit(rt, "m")
    held_on = held.future.result()
    name = held_on.target.upstream.name
    other = "b" if name == "a" else "a"
    gone = BASE.replace("members: [a, b]", f"members: [{other}]").replace(
        "tiers: [ { upstreams: [a, b] } ]", f"tiers: [ {{ upstreams: [{other}] }} ]"
    )
    gone = "\n".join(
        line for line in gone.splitlines() if not line.startswith(f"  - {{ name: {name},")
    )
    rt.apply_reload(parse_config(gone))
    assert name not in rt.upstreams and name not in rt.clients
    assert rt.scheduler.in_flight[name] == 1  # still counted while it runs
    rt.health.record_request(name, False, "late failure")  # must not blow up
    held_on.release()
    assert name not in rt.scheduler.in_flight
    await rt.aclose()


async def test_queued_request_for_a_removed_model_is_failed_cleanly():
    rt = runtime_for(BASE.replace("members: [a, b]", "members: [a]"))
    submit(rt)
    waiting = submit(rt)
    renamed = BASE.replace("members: [a, b]", "members: [a]").replace("name: m,", "name: other,")
    rt.apply_reload(parse_config(renamed))
    with pytest.raises(ProxyError) as caught:
        waiting.future.result()
    assert caught.value.code == "model_removed"
    await rt.aclose()


async def test_health_state_survives_a_reload_but_a_moved_upstream_starts_over():
    text = BASE.replace("probe: none", "probe: models", 1)
    rt = runtime_for(text)
    rt.health.record_probe("a", True)
    assert rt.state_of("a") == "healthy"
    rt.apply_reload(parse_config(text.replace("max_concurrent: 1", "max_concurrent: 3", 1)))
    assert rt.state_of("a") == "healthy"  # same address: nothing to re-learn
    rt.apply_reload(parse_config(text.replace("a.test", "elsewhere.test", 1)))
    assert rt.state_of("a") == "unknown"  # a different server: it must be probed again
    await rt.aclose()


async def test_keys_and_adapter_settings_apply_live_through_the_service(tmp_path):
    async with fake_upstream() as fake:
        text = f"""
upstreams:
  - {{ name: a, type: openai, base_url: "{fake.url}/v1", max_concurrent: 2, health: {{ probe: none }} }}
routers:
  r: {{ tiers: [ {{ upstreams: [a] }} ] }}
models:
  - {{ name: m, router: r, members: [a] }}
keys:
  - {{ name: one, key: first-secret-123456 }}
"""
        directory = write_config(tmp_path / "config", text)
        rt = Runtime(load_config(directory))
        app = create_service_app(rt.loaded, rt)
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://s"
        ) as c:
            ok = await c.post(
                "/v1/chat/completions",
                json=body,
                headers={"authorization": "Bearer first-secret-123456"},
            )
            assert ok.status_code == 200
            keys = directory / "keys.yaml"
            keys.write_text(keys.read_text().replace("first-secret-123456", "second-secret-12345"))
            rt.reload_from_file()
            old = await c.post(
                "/v1/chat/completions",
                json=body,
                headers={"authorization": "Bearer first-secret-123456"},
            )
            new = await c.post(
                "/v1/chat/completions",
                json=body,
                headers={"authorization": "Bearer second-secret-12345"},
            )
            assert (old.status_code, new.status_code) == (401, 200)
        await rt.aclose()


async def test_admin_flags_are_live_but_listener_settings_need_a_restart():
    rt = runtime_for(BASE)
    result = rt.apply_reload(
        parse_config(BASE + "admin: { allow_config_edit: true, metrics: true, port: 4555 }\n")
    )
    assert result.needs_restart == ["admin"] and result.applied == ["admin"]
    assert rt.config.admin.allow_config_edit and rt.config.admin.metrics
    assert rt.config.admin.port == 4001
    await rt.aclose()


# --------------------------------------------------------------------- metrics


def test_metrics_render_counters_histograms_and_gauges():
    m = Metrics()
    m.inc("attorouter_requests_total", {"key": 'k"1', "outcome": "ok"})
    m.inc("attorouter_requests_total", {"key": 'k"1', "outcome": "ok"})
    m.observe("attorouter_queue_wait_seconds", {"model": "m"}, 0.02)
    m.observe("attorouter_queue_wait_seconds", {"model": "m"}, 100)
    text = m.render([("attorouter_queue_depth", "Waiting.", [({"router": "r"}, 3)])])
    assert (
        "# TYPE attorouter_queue_depth gauge" in text
        and 'attorouter_queue_depth{router="r"} 3' in text
    )
    assert 'attorouter_requests_total{key="k\\"1",outcome="ok"} 2' in text
    assert 'attorouter_queue_wait_seconds_bucket{model="m",le="0.025"} 1' in text
    assert 'attorouter_queue_wait_seconds_bucket{model="m",le="+Inf"} 2' in text
    assert 'attorouter_queue_wait_seconds_count{model="m"} 2' in text


# ---------------------------------------------------------------- admin API


def admin_client(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://localhost:4001",
        headers={"host": "localhost:4001"},
    )


EDITABLE = (
    BASE
    + """
admin: { allow_config_edit: true }
keys:
  - { name: kitchen, key: "literal-secret-value", priority: 100 }
  - { name: ci, key: "${CI_KEY}" }
"""
)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("CI_KEY", "ci-secret-from-env")
    directory = write_config(tmp_path / "config", EDITABLE)
    for file in directory.glob("*.yaml"):
        file.write_text("# my homelab\n" + file.read_text())
    rt = Runtime(load_config(directory))
    return directory, rt, admin_client(create_admin_app(rt.loaded, rt))


def snapshot(directory):
    """Every file's text, to prove nothing was written."""
    return {f.name: f.read_text() for f in sorted(directory.iterdir())}


async def test_config_view_is_masked_when_editing_is_off(tmp_path, monkeypatch):
    monkeypatch.setenv("CI_KEY", "x")
    directory = write_config(
        tmp_path / "config", EDITABLE.replace("admin: { allow_config_edit: true }", "")
    )
    (directory / "keys.yaml").write_text((directory / "keys.yaml").read_text() + "\n# keep me\n")
    rt = Runtime(load_config(directory))
    async with admin_client(create_admin_app(rt.loaded, rt)) as c:
        listing = (await c.get("/admin/config")).json()
        assert listing["directory"] == str(directory)
        assert [f["name"] for f in listing["files"]][:2] == ["server.yaml", "admin.yaml"]
        assert not any(f["editable"] for f in listing["files"])
        data = (await c.get("/admin/config/keys")).json()
        assert data["editable"] is False and data["masked"] is True
        assert "literal-secret-value" not in data["text"] and "********" in data["text"]
        assert "${CI_KEY}" in data["text"] and "# keep me" in data["text"]
        assert (await c.put("/admin/config/keys", json={"text": "x"})).status_code == 403
        assert (await c.post("/admin/keys", json={"name": "n"})).status_code == 403
        assert (await c.get("/admin/config/nope")).status_code == 404
    await rt.aclose()


def test_mask_secrets_keeps_references_and_hashes():
    text = (
        "upstreams:\n  - { name: a, api_key: sk-real, headers: { x-token: abc } }\nkeys:\n  - { name: k, key: 'sha256:%s' }\n  - { name: j, key: '${E}' }\n"
        % ("0" * 64)
    )
    out = mask_secrets(text)
    assert "sk-real" not in out and "abc" not in out and "sha256:" in out and "${E}" in out


async def test_config_save_validates_backs_up_applies_and_guards_the_etag(setup):
    directory, rt, client = setup
    path = directory / "upstreams.yaml"
    async with client as c:
        got = (await c.get("/admin/config/upstreams")).json()
        assert (
            got["editable"] and got["text"].startswith("# my homelab") and got["path"] == str(path)
        )
        new_text = got["text"].replace("max_concurrent: 1", "max_concurrent: 4", 1)
        before = snapshot(directory)

        bad = await c.put(
            "/admin/config/upstreams", json={"text": "upstreams: [", "etag": got["etag"]}
        )
        assert bad.status_code == 422 and bad.json()["problems"]
        wrong_key = await c.put(
            "/admin/config/upstreams",
            json={"text": new_text + "\nbogus: 1\n", "etag": got["etag"]},
        )
        assert wrong_key.status_code == 422
        assert "unexpected top-level key 'bogus'" in wrong_key.json()["problems"][0]
        assert snapshot(directory) == before  # nothing was written

        saved = await c.put("/admin/config/upstreams", json={"text": new_text, "etag": got["etag"]})
        assert saved.status_code == 200, saved.text
        body = saved.json()
        assert body["applied"] == ["upstreams"]
        assert body["backup"].startswith("upstreams.yaml.bak.")
        assert path.read_text() == new_text  # verbatim, comments included
        assert (directory / body["backup"]).read_text() == got["text"]
        assert rt.upstreams["a"].max_concurrent == 4  # applied live

        stale = await c.put("/admin/config/upstreams", json={"text": new_text, "etag": got["etag"]})
        assert stale.status_code == 409  # the file changed since this etag
    await rt.aclose()


async def test_a_file_is_validated_with_the_others_before_it_is_written(setup):
    directory, rt, client = setup
    async with client as c:
        got = (await c.get("/admin/config/models")).json()
        before = snapshot(directory)
        r = await c.put(
            "/admin/config/models",
            json={"text": got["text"].replace("router: r", "router: nope")},
        )
        assert r.status_code == 422 and any("unknown router" in p for p in r.json()["problems"])
        assert any(p.startswith("models.yaml: ") for p in r.json()["problems"])
        assert snapshot(directory) == before
    await rt.aclose()


async def test_only_the_listed_files_can_be_edited_and_true_leaves_out_admin(tmp_path, monkeypatch):
    monkeypatch.setenv("CI_KEY", "ci-secret-from-env")
    base = EDITABLE.replace(
        "admin: { allow_config_edit: true }", "admin: { allow_config_edit: [keys] }"
    )
    directory = write_config(tmp_path / "config", base)
    rt = Runtime(load_config(directory))
    async with admin_client(create_admin_app(rt.loaded, rt)) as c:
        files = (await c.get("/admin/state")).json()["config"]["files"]
        assert [name for name, ok in files.items() if ok] == ["keys"]
        # keys.yaml may be written ...
        assert (await c.post("/admin/keys", json={"name": "phone"})).status_code == 201
        # ... but upstreams, routers, models and the pause button may not
        for call in (
            c.put("/admin/config/upstreams", json={"text": "upstreams: []"}),
            c.get("/admin/entries/upstreams/a"),
            c.delete("/admin/entries/models/m"),
            c.post("/admin/upstreams/a/pause"),
            c.put("/admin/config/admin", json={"text": "admin: {}"}),
        ):
            r = await call
            assert r.status_code == 403 and "allow_config_edit" in r.json()["error"]
    await rt.aclose()

    everything = write_config(tmp_path / "all", EDITABLE)  # allow_config_edit: true
    rt = Runtime(load_config(everything))
    async with admin_client(create_admin_app(rt.loaded, rt)) as c:
        files = (await c.get("/admin/state")).json()["config"]["files"]
        assert not files["admin"] and files["keys"] and files["upstreams"] and files["server"]
    await rt.aclose()


async def test_a_file_that_does_not_exist_yet_is_created_on_first_use(tmp_path):
    base = EDITABLE.split("keys:")[0]
    directory = write_config(tmp_path / "config", base)
    assert not (directory / "keys.yaml").exists()
    rt = Runtime(load_config(directory))
    async with admin_client(create_admin_app(rt.loaded, rt)) as c:
        listing = {f["section"]: f for f in (await c.get("/admin/config")).json()["files"]}
        assert listing["keys"]["exists"] is False and listing["keys"]["editable"] is True
        assert (await c.post("/admin/keys", json={"name": "first"})).status_code == 201
        assert "name: first" in (directory / "keys.yaml").read_text()
        assert [k.name for k in rt.keys] == ["first"]
    await rt.aclose()


async def test_backups_are_pruned_to_the_configured_count(tmp_path):
    directory = write_config(
        tmp_path / "config", BASE + "admin: { allow_config_edit: true, config_backups: 2 }\n"
    )
    rt = Runtime(load_config(directory))
    async with admin_client(create_admin_app(rt.loaded, rt)) as c:
        for n in range(2, 6):
            got = (await c.get("/admin/config/upstreams")).json()
            r = await c.put(
                "/admin/config/upstreams",
                json={
                    "text": got["text"].replace(
                        f"max_concurrent: {n - 1}", f"max_concurrent: {n}", 1
                    ),
                    "etag": got["etag"],
                },
            )
            assert r.status_code == 200
    assert len(list(directory.glob("upstreams.yaml.bak.*"))) == 2
    await rt.aclose()


async def test_key_lifecycle_create_toggle_rotate(setup):
    directory, rt, client = setup
    path = directory / "keys.yaml"
    async with client as c:
        created = await c.post(
            "/admin/keys",
            json={"name": "phone", "priority": 5, "models": ["m"], "capture_bodies": True},
        )
        assert created.status_code == 201
        plaintext = created.json()["key"]
        assert plaintext.startswith("sk-attorouter-") and created.json()["storage"] == "sha256"
        saved = path.read_text()
        assert plaintext not in saved and "sha256:" in saved and "# my homelab" in saved
        key = next(k for k in rt.keys if k.name == "phone")  # live immediately
        assert verify_key(plaintext, key.key) and key.capture_bodies and key.models == ["m"]

        listed = {k["name"]: k for k in (await c.get("/admin/keys")).json()}
        assert (
            listed["kitchen"]["storage"] == "plaintext" and listed["ci"]["storage"] == "reference"
        )
        assert all("key" not in k for k in listed.values())

        assert (await c.post("/admin/keys", json={"name": "phone"})).status_code == 409
        assert (
            await c.post("/admin/keys", json={"name": "x", "models": ["nope"]})
        ).status_code == 400
        assert (
            await c.post("/admin/keys", json={"name": "x", "priority": "high"})
        ).status_code == 400

        patched = await c.patch(
            "/admin/keys/phone", json={"enabled": False, "capture_bodies": False, "models": None}
        )
        assert patched.status_code == 200
        key = next(k for k in rt.keys if k.name == "phone")
        assert not key.enabled and not key.capture_bodies and key.models is None

        rotated = await c.post("/admin/keys/phone/rotate")
        fresh = rotated.json()["key"]
        key = next(k for k in rt.keys if k.name == "phone")
        assert (
            fresh != plaintext and verify_key(fresh, key.key) and not verify_key(plaintext, key.key)
        )
        assert (await c.post("/admin/keys/ci/rotate")).status_code == 409  # lives in an env var
        assert (await c.post("/admin/keys/ghost/rotate")).status_code == 404
        assert (await c.patch("/admin/keys/phone", json={})).status_code == 400
    await rt.aclose()


async def test_models_dry_run_and_sessions(setup):
    path, rt, client = setup
    async with client as c:
        models = (await c.get("/admin/models")).json()
        assert models["models"][0]["name"] == "m" and models["routers"]["r"]["tiers"][0][
            "upstreams"
        ] == ["a", "b"]

        plan = (await c.post("/admin/route/dry-run", json={"model": "m", "key": "kitchen"})).json()
        assert plan["tiers"][0]["members"][0]["verdict"] == "eligible, slot free"
        assert "served by tier 1" in plan["outcome"]

        lease = rt.scheduler.submit(
            rt.groups["m"], owner="o", owner_limit=None, priority=1, assessment=Assessment()
        )
        lease2 = rt.scheduler.submit(
            rt.groups["m"], owner="o", owner_limit=None, priority=1, assessment=Assessment()
        )
        busy = (await c.post("/admin/route/dry-run", json={"model": "m"})).json()
        assert busy["outcome"].startswith("queued at tier 1")
        assert {m["verdict"] for m in busy["tiers"][0]["members"]} == {
            "eligible, but every slot is busy"
        }
        lease.future.result().release()
        lease2.future.result().release()

        assert (await c.post("/admin/route/dry-run", json={"model": "nope"})).status_code == 404
        assert (
            await c.post("/admin/route/dry-run", json={"model": "m", "key": "ghost"})
        ).status_code == 404
        assert (await c.get("/admin/sessions")).json() == []
    await rt.aclose()


async def test_dry_run_reports_context_skips_and_paused_members(tmp_path):
    text = BASE.replace(
        'a.test/v1", max_concurrent: 1', 'a.test/v1", context: 1000, max_concurrent: 1'
    ).replace("name: b,", "name: b, paused: true,")
    rt = runtime_for(text)
    async with admin_client(create_admin_app(rt.loaded, rt)) as c:
        plan = (
            await c.post(
                "/admin/route/dry-run",
                json={"model": "m", "prompt_tokens": 5000, "output_tokens": 100},
            )
        ).json()
        verdicts = [m["verdict"] for m in plan["tiers"][0]["members"]]
        # input room = 1000 − 100 reserved for the reply
        assert "input 900" in verdicts[0] and verdicts[1] == "not used: paused"
        assert plan["outcome"].startswith("queued: no member can take this request")
    await rt.aclose()


async def test_metrics_endpoint_is_off_by_default_and_counts_requests(tmp_path):
    async with fake_upstream() as fake:
        text = (
            f"""
upstreams:
  - {{ name: a, type: openai, base_url: "{fake.url}/v1", max_concurrent: 2, health: {{ probe: none }} }}
routers:
  r: {{ tiers: [ {{ upstreams: [a] }} ] }}
models:
  - {{ name: m, router: r, members: [a] }}
"""
            + OPEN_KEY
        )
        off = Runtime(parse_config(text))
        async with admin_client(create_admin_app(off.loaded, off)) as c:
            assert (await c.get("/metrics")).status_code == 404
        await off.aclose()

        rt = Runtime(parse_config(text + "admin: { metrics: true }\n"))
        service = create_service_app(rt.loaded, rt)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service), base_url="http://s"
        ) as c:
            r = await c.post(
                "/v1/chat/completions",
                json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r.status_code == 200
            await c.post("/v1/chat/completions", json={"model": "ghost", "messages": []})
        async with admin_client(create_admin_app(rt.loaded, rt)) as c:
            text = (await c.get("/metrics")).text
        assert (
            'attorouter_requests_total{key="anonymous",model="m",outcome="ok",router="r",'
            'upstream="a"} 1' in text
        )
        assert (
            'attorouter_tokens_total{key="anonymous",model="m",router="r",type="prompt",'
            'upstream="a"} 7' in text
        )
        assert 'attorouter_upstream_up{upstream="a"} 1' in text
        assert 'attorouter_request_duration_seconds_count{model="m",upstream="a"} 1' in text
        assert "attorouter_queue_depth" in text and "attorouter_config_reload_ok 1" in text
        await rt.aclose()


# ------------------------------------------------- upstream / router / model entries


async def test_entries_can_be_read_added_replaced_and_deleted(setup):
    directory, rt, client = setup
    async with client as c:
        got = await c.get("/admin/entries/upstreams/a")
        assert got.status_code == 200
        text = got.json()["text"]
        assert "name: a" in text and "max_concurrent: 1" in text and "{" not in text  # spread out

        c_up = 'name: c\ntype: openai\nbase_url: "http://c.test/v1"\nmax_concurrent: 2\nhealth: { probe: none }\n'
        created = await c.post("/admin/entries/upstreams", json={"name": "c", "text": c_up})
        assert created.status_code == 200, created.text
        assert "c" in rt.upstreams and "# my homelab" in (directory / "upstreams.yaml").read_text()
        again = await c.post("/admin/entries/upstreams", json={"name": "c", "text": c_up})
        assert again.status_code == 400 and "already exists" in again.json()["error"]

        edited = text.replace("max_concurrent: 1", "max_concurrent: 7")
        assert (await c.put("/admin/entries/upstreams/a", json={"text": edited})).status_code == 200
        assert rt.upstreams["a"].max_concurrent == 7

        renamed = await c.put(
            "/admin/entries/upstreams/a", json={"text": edited.replace("name: a", "name: z")}
        )
        assert renamed.status_code == 400
        assert (
            await c.put("/admin/entries/upstreams/nope", json={"text": c_up})
        ).status_code == 400

        # a router, which is keyed by its name
        router = "queue: { max_wait: 1s }\ntiers:\n  - upstreams: [a, b, c]\n"
        assert (
            await c.post("/admin/entries/routers", json={"name": "r2", "text": router})
        ).status_code == 200
        assert "r2" in rt.config.routers
        model = "router: r2\nmembers: [c]\n"
        assert (
            await c.post("/admin/entries/models", json={"name": "only-c", "text": model})
        ).status_code == 200
        assert "only-c" in rt.groups

        # deleting something still in use is refused and nothing is written
        before = snapshot(directory)
        used = await c.delete("/admin/entries/upstreams/c")
        assert used.status_code == 422 and any("c" in p for p in used.json()["problems"])
        assert snapshot(directory) == before
        assert (await c.delete("/admin/entries/models/only-c")).status_code == 200
        assert (await c.delete("/admin/entries/routers/r2")).status_code == 200
        assert (await c.delete("/admin/entries/upstreams/c")).status_code == 200
        assert "c" not in rt.upstreams and "only-c" not in rt.groups
        assert (await c.delete("/admin/entries/upstreams/c")).status_code == 400
        assert (await c.get("/admin/entries/upstreams/c")).status_code == 404
        assert (await c.get("/admin/entries/keys/kitchen")).status_code == 404
    await rt.aclose()


async def test_a_bad_entry_is_rejected_without_touching_the_file(setup):
    directory, rt, client = setup
    before = snapshot(directory)
    async with client as c:
        for text in ("max_concurrent: [", "- a\n- b\n", "type: openai\nbase_url: nope\n"):
            r = await c.post("/admin/entries/upstreams", json={"name": "d", "text": text})
            assert r.status_code in (400, 422), (text, r.text)
        assert (await c.post("/admin/entries/upstreams", json={"text": "x: 1"})).status_code == 400
    assert snapshot(directory) == before
    await rt.aclose()


async def test_entry_editing_needs_editing_enabled(tmp_path):
    rt = Runtime(load_config(write_config(tmp_path / "config", BASE)))
    async with admin_client(create_admin_app(rt.loaded, rt)) as c:
        assert (await c.get("/admin/entries/upstreams/a")).status_code == 403
        assert (await c.delete("/admin/entries/upstreams/a")).status_code == 403
        assert (await c.delete("/admin/keys/x")).status_code == 403
    await rt.aclose()


async def test_a_key_can_be_deleted(setup):
    directory, rt, client = setup
    path = directory / "keys.yaml"
    async with client as c:
        assert (await c.delete("/admin/keys/ghost")).status_code == 404
        deleted = await c.delete("/admin/keys/kitchen")
        assert deleted.status_code == 200
        assert [k.name for k in rt.keys] == ["ci"]
        assert "kitchen" not in path.read_text() and "# my homelab" in path.read_text()
    await rt.aclose()


async def test_a_name_with_slashes_can_be_patched_rotated_and_deleted(setup):
    """The page sends the name percent-encoded; the server sees the slashes decoded."""
    from urllib.parse import quote

    directory, rt, client = setup
    name = "https://paperless.example.net"
    url = f"/admin/keys/{quote(name, safe='')}"
    async with client as c:
        assert (await c.post("/admin/keys", json={"name": name})).status_code == 201
        assert (await c.patch(url, json={"priority": 3})).status_code == 200
        assert (await c.post(f"{url}/rotate")).status_code == 200
        assert (await c.delete(url)).status_code == 200
        assert name not in [k.name for k in rt.keys]
    await rt.aclose()


async def test_generated_keys_use_the_configured_prefix_unless_one_is_given(tmp_path):
    directory = write_config(
        tmp_path / "config", BASE + "admin: { allow_config_edit: true, key_prefix: home- }\n"
    )
    rt = Runtime(load_config(directory))
    async with admin_client(create_admin_app(rt.loaded, rt)) as c:
        assert (await c.get("/admin/state")).json()["config"]["key_prefix"] == "home-"
        default = (await c.post("/admin/keys", json={"name": "one"})).json()["key"]
        custom = (await c.post("/admin/keys", json={"name": "two", "prefix": "ci_"})).json()["key"]
        bare = (await c.post("/admin/keys", json={"name": "three", "prefix": ""})).json()["key"]
        rotated = (await c.post("/admin/keys/one/rotate")).json()["key"]
        assert (
            default.startswith("home-") and custom.startswith("ci_") and rotated.startswith("home-")
        )
        assert not bare.startswith(("home-", "ci_")) and len(bare) >= 40
        for bad in ("has space", "x" * 33, 5):
            r = await c.post("/admin/keys", json={"name": "bad", "prefix": bad})
            assert r.status_code == 400, bad
    await rt.aclose()


async def test_an_empty_config_directory_starts_and_can_be_filled_in_from_the_ui(tmp_path):
    directory = tmp_path / "config"
    directory.mkdir()
    (directory / "admin.yaml").write_text("admin: { allow_config_edit: true }\n")
    loaded = load_config(directory)  # no upstreams.yaml at all
    assert loaded.config.upstreams == [] and any("no upstreams" in w for w in loaded.warnings)
    assert any("Manage page" in w for w in loaded.warnings)

    async with fake_upstream() as fake:
        rt = Runtime(loaded)
        service = create_service_app(rt.loaded, rt)
        async with (
            admin_client(create_admin_app(rt.loaded, rt)) as admin,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=service), base_url="http://s"
            ) as api,
        ):
            body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
            # with no keys nobody gets in; make one in the UI first
            assert (await api.get("/v1/models")).status_code == 401
            secret = (await admin.post("/admin/keys", json={"name": "first"})).json()["key"]
            auth = {"authorization": f"Bearer {secret}"}
            assert (await api.get("/v1/models", headers=auth)).json()["data"] == []
            assert (
                await api.post("/v1/chat/completions", json=body, headers=auth)
            ).status_code == 404

            upstream = f'type: openai\nbase_url: "{fake.url}/v1"\nmax_concurrent: 1\nhealth: {{ probe: none }}\n'
            made = await admin.post(
                "/admin/entries/upstreams", json={"name": "a", "text": upstream}
            )
            assert made.status_code == 200, made.text  # upstreams.yaml did not exist yet
            router = "tiers: [ { upstreams: [a] } ]\n"
            assert (
                await admin.post("/admin/entries/routers", json={"name": "r", "text": router})
            ).status_code == 200
            model = "router: r\nmembers: [a]\n"
            assert (
                await admin.post("/admin/entries/models", json={"name": "m", "text": model})
            ).status_code == 200
            assert sorted(p.name for p in directory.iterdir() if p.suffix == ".yaml") == [
                "admin.yaml",
                "keys.yaml",
                "models.yaml",
                "routers.yaml",
                "upstreams.yaml",
            ]
            assert (
                await api.post("/v1/chat/completions", json=body, headers=auth)
            ).status_code == 200
        await rt.aclose()
