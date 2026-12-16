import re
import types
import typing

from pydantic import BaseModel

from attorouter.admin import create_admin_app
from attorouter.admin.forms import FORMS
from attorouter.config import load_config
from attorouter.config.schema import (
    AccessKey,
    AdaptersConfig,
    AdminConfig,
    ModelGroup,
    ResponsePinsConfig,
    Router,
    ServerConfig,
    StatsConfig,
    Upstream,
)
from attorouter.core import Runtime

from .support import write_config
from .test_manage import BASE, admin_client


def model_of(annotation) -> type[BaseModel] | None:
    """The BaseModel behind ``Foo``, ``list[Foo]`` or ``Foo | None``."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    for arg in typing.get_args(annotation):
        if isinstance(arg, type | types.GenericAlias | typing._GenericAlias) or arg is None:
            found = model_of(arg) if arg is not None else None
            if found is not None:
                return found
    return None


def check(spec, model: type[BaseModel], path: str, problems: list[str]) -> None:
    keys = [f["key"] for f in spec]
    expected = (
        set(model.model_fields) - {"name", "key"}
        if model is AccessKey
        else (set(model.model_fields) - {"name"})
    )
    for missing in sorted(expected - set(keys)):
        problems.append(f"{path}.{missing} is in the schema but not in the form")
    for extra in sorted(set(keys) - expected):
        problems.append(f"{path}.{extra} is in the form but not in the schema")
    for field in spec:
        if "fields" in field and field["key"] in model.model_fields:
            nested = model_of(model.model_fields[field["key"]].annotation)
            if nested is None:
                problems.append(f"{path}.{field['key']} has no nested model")
            else:
                check(field["fields"], nested, f"{path}.{field['key']}", problems)


def test_the_forms_cover_every_setting_in_the_schema():
    problems: list[str] = []
    check(FORMS["upstreams"], Upstream, "upstream", problems)
    check(FORMS["models"], ModelGroup, "model", problems)
    check(FORMS["routers"], Router, "router", problems)
    check(FORMS["server"], ServerConfig, "server", problems)
    check(FORMS["admin"], AdminConfig, "admin", problems)
    check(FORMS["stats"], StatsConfig, "stats", problems)
    check(FORMS["adapters"], AdaptersConfig, "adapters", problems)
    check(FORMS["response_pins"], ResponsePinsConfig, "response_pins", problems)
    check(FORMS["keys"], AccessKey, "key", problems)
    assert problems == []


def test_form_defaults_match_the_schema():
    upstream = Upstream.model_validate(
        {"name": "a", "type": "openai", "base_url": "http://a/v1", "max_concurrent": 1}
    )
    for field in FORMS["upstreams"]:
        if field["type"] in ("bool", "int", "select") and "default" in field:
            assert getattr(upstream, field["key"]) == field["default"], field["key"]
    router = Router.model_validate({"tiers": [{"upstreams": ["a"]}]})
    assert router.queue.max_depth == 200 and router.retry.attempts == 2
    assert router.session_affinity.repin is True and router.context_check.default_output == 1024
    assert router.prompt_cache.anthropic.auto_cache_control is True


UP = {"type": "openai", "base_url": "http://c.test/v1", "max_concurrent": 2}


async def test_forms_write_data_and_keep_what_they_did_not_touch(tmp_path):
    directory = write_config(tmp_path / "config", BASE + "admin: { allow_config_edit: true }\n")
    upstreams = directory / "upstreams.yaml"
    upstreams.write_text(
        upstreams.read_text().replace(
            "upstreams:\n", "upstreams:\n  # the machine in the garage\n", 1
        )
        + "# trailing note\n"
    )
    rt = Runtime(load_config(directory))
    async with admin_client(create_admin_app(rt.loaded, rt)) as c:
        spec = (await c.get("/admin/forms")).json()
        assert set(spec) == set(FORMS) and "stats" in spec

        got = (await c.get("/admin/entries/upstreams/a")).json()
        assert got["data"]["max_concurrent"] == 1 and "name" not in got["data"]
        assert got["data"]["health"] == {"probe": "none"}

        # change a slot count, add a timeout, clear nothing else
        r = await c.put(
            "/admin/entries/upstreams/a",
            json={"data": {"max_concurrent": 3, "timeout": {"first_byte": "30s"}}},
        )
        assert r.status_code == 200, r.text
        text = upstreams.read_text()
        assert "# the machine in the garage" in text and "# trailing note" in text
        assert rt.upstreams["a"].max_concurrent == 3
        assert rt.upstreams["a"].timeout.first_byte == 30
        assert rt.upstreams["a"].health.probe == "none"  # untouched

        # a null removes a key, and a nested block emptied this way disappears entirely
        r = await c.put(
            "/admin/entries/upstreams/a",
            json={"data": {"timeout": {"first_byte": None}, "health": {"probe": None}}},
        )
        assert r.status_code == 200
        entry = (await c.get("/admin/entries/upstreams/a")).json()["data"]
        assert "timeout" not in entry and "health" not in entry

        # create from nothing: nulls and empty groups are not written
        created = await c.post(
            "/admin/entries/upstreams",
            json={"name": "c", "data": {**UP, "api_key": None, "timeout": {"idle": None}}},
        )
        assert created.status_code == 200, created.text
        saved = (await c.get("/admin/entries/upstreams/c")).json()["data"]
        assert saved == UP and list(rt.upstreams)[-1] == "c"
        assert "name: c" in upstreams.read_text()

        # invalid data is refused with the reasons and writes nothing
        before = upstreams.read_text()
        bad = await c.put("/admin/entries/upstreams/c", json={"data": {"max_concurrent": 0}})
        assert bad.status_code == 422 and bad.json()["problems"]
        assert upstreams.read_text() == before

        # routers and model groups
        router = {
            "tiers": [
                {
                    "upstreams": ["a", "b"],
                    "select": "least_busy",
                    "fall_through": ["unavailable", "busy"],
                    "busy_wait": "5s",
                },
                {"upstreams": ["c"]},
            ],
            "session_affinity": {"enabled": True, "keys": ["conversation"]},
        }
        assert (
            await c.post("/admin/entries/routers", json={"name": "r2", "data": router})
        ).status_code == 200
        assert rt.config.routers["r2"].tiers[0].select == "least_busy"
        assert rt.config.routers["r2"].session_affinity.keys == ["conversation"]
        group = {
            "router": "r2",
            "members": [{"upstream": "c", "model": "real-name", "context": 8000}],
            "kind": ["chat"],
        }
        assert (
            await c.post("/admin/entries/models", json={"name": "g", "data": group})
        ).status_code == 200
        member = rt.groups["g"].members[0]
        assert (member.model, member.context) == ("real-name", 8000)

        # a form can also change a router in place
        edit = await c.put(
            "/admin/entries/routers/r2",
            json={"data": {"queue": {"max_depth": 5}, "retry": {"attempts": 0}}},
        )
        assert edit.status_code == 200 and rt.config.routers["r2"].queue.max_depth == 5
        assert rt.config.routers["r2"].tiers[1].upstreams == ["c"]

        for body in ({}, {"data": []}, {"text": 5}):
            assert (await c.put("/admin/entries/upstreams/a", json=body)).status_code == 400
        assert (await c.put("/admin/entries/upstreams/ghost", json={"data": UP})).status_code == 400
        assert (
            await c.post("/admin/entries/upstreams", json={"name": "a", "data": UP})
        ).status_code == 400
    await rt.aclose()


def test_the_page_can_draw_every_field_type():
    """form.js needs a control for each type the specs use."""
    from pathlib import Path

    import attorouter.admin

    script = (Path(attorouter.admin.__file__).parent / "ui" / "form.js").read_text()
    drawn = set(re.findall(r"^  (\w+)\(f, v", script, re.M)) | {"object", "repeat"}

    def types(fields):
        for field in fields:
            yield field["type"]
            yield from types(field.get("fields", []))

    used = {t for spec in FORMS.values() for t in types(spec)}
    assert used <= drawn, used - drawn


def test_settings_defaults_match_the_schema():
    for name, model in (
        ("server", ServerConfig),
        ("admin", AdminConfig),
        ("stats", StatsConfig),
        ("adapters", AdaptersConfig),
        ("response_pins", ResponsePinsConfig),
    ):
        built = model()
        for field in FORMS[name]:
            if field["type"] in ("bool", "int", "select") and "default" in field:
                assert getattr(built, field["key"]) == field["default"], (name, field["key"])
    stats = StatsConfig()
    assert [(t.bucket, t.retention) for t in stats.tiers] == [
        (3600.0, 30 * 86400.0),
        (86400.0, 365 * 86400.0),
    ]


async def test_settings_forms_change_only_what_they_set(tmp_path):
    directory = write_config(
        tmp_path / "config", BASE + "admin: { allow_config_edit: [stats, server, admin] }\n"
    )
    stats_file = directory / "stats.yaml"
    stats_file.write_text("# how long we keep things\nstats:\n  flush_interval: 1m  # often\n")
    rt = Runtime(load_config(directory))
    async with admin_client(create_admin_app(rt.loaded, rt)) as c:
        got = (await c.get("/admin/config/stats")).json()
        assert got["data"] == {"flush_interval": "1m"} and got["editable"]

        r = await c.put(
            "/admin/config/stats",
            json={"data": {"enabled": False, "flush_interval": None, "file": "s.json"}},
        )
        assert r.status_code == 200, r.text
        text = stats_file.read_text()
        assert "# how long we keep things" in text and "flush_interval" not in text
        stats = load_config(directory).config.stats
        assert stats.enabled is False and stats.flush_interval == 300.0
        assert "stats" in " ".join(r.json()["needs_restart"])

        # a bad value is refused with the reason and the file stays as it was
        before = stats_file.read_text()
        bad = await c.put("/admin/config/stats", json={"data": {"tiers": [{"bucket": "x"}]}})
        assert bad.status_code == 422 and bad.json()["problems"]
        assert stats_file.read_text() == before

        # a file with no block yet gets one; an emptied block goes away again
        r = await c.put("/admin/config/server", json={"data": {"port": 4100}})
        assert r.status_code == 200 and "port: 4100" in (directory / "server.yaml").read_text()
        r = await c.put("/admin/config/server", json={"data": {"port": None}})
        assert r.status_code == 200 and "port" not in (directory / "server.yaml").read_text()

        # allow_config_edit round-trips as false, true or a list
        for value in (True, ["stats", "admin"], False):
            r = await c.put("/admin/config/admin", json={"data": {"allow_config_edit": value}})
            assert r.status_code == 200, r.text
            admin = (await c.get("/admin/config/admin")).json()
            if value is False:  # nothing may be edited any more, but the form still shows it
                assert admin["editable"] is False
            elif admin["editable"]:
                assert admin["data"]["allow_config_edit"] == value
            if not admin["editable"]:
                break
    await rt.aclose()
