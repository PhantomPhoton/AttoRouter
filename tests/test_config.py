import pytest

from attorouter.config import ConfigError, load_config, parse_config
from attorouter.config.types import parse_duration, parse_percent

from .conftest import EXAMPLE
from .support import write_config


def problems_for(text: str, **kw) -> list[str]:
    with pytest.raises(ConfigError) as exc:
        parse_config(text, **kw)
    return exc.value.problems


def test_example_config_loads_without_warnings(example_env):
    loaded = load_config(EXAMPLE)
    assert [u.name for u in loaded.config.upstreams] == ["gpu-box", "spare-3090", "cloud"]
    assert loaded.warnings == []


def test_durations_and_percent():
    assert parse_duration("500ms") == 0.5
    assert parse_duration("10s") == 10
    assert parse_duration("5m") == 300
    assert parse_duration("1h") == 3600
    assert parse_duration("30d") == 30 * 86400
    assert parse_duration(0) == 0
    with pytest.raises(ValueError):
        parse_duration(10)  # needs a unit
    with pytest.raises(ValueError):
        parse_duration("soon")
    assert parse_percent("10%") == pytest.approx(0.10)
    with pytest.raises(ValueError):
        parse_percent(10)


def test_member_model_defaults_to_group_name_and_shorthands(minimal_yaml):
    cfg = parse_config(minimal_yaml).config
    assert [(m.upstream, m.model) for m in cfg.models[0].members] == [("a", "m"), ("b", "m")]

    text = minimal_yaml.replace("members: [a, b]", 'members: ["a/llama3.1:8b", "b/org/model"]')
    members = parse_config(text).config.models[0].members
    assert [(m.upstream, m.model) for m in members] == [("a", "llama3.1:8b"), ("b", "org/model")]


def test_members_inherit_context_and_tokenizer_from_upstream(minimal_yaml):
    members = parse_config(minimal_yaml).config.models[0].members
    assert members[0].context is None
    assert members[1].context == 8192
    assert members[1].tokenizer == "estimate"

    text = minimal_yaml.replace("members: [a, b]", "members: [a, { upstream: b, context: 4096 }]")
    assert parse_config(text).config.models[0].members[1].context == 4096


def test_tier_fall_through_defaults_and_busy_wait(minimal_yaml):
    cfg = parse_config(minimal_yaml).config
    assert cfg.routers["r"].tiers[0].fall_through == ["unavailable"]

    text = minimal_yaml.replace(
        "- upstreams: [a]", "- upstreams: [a]\n        fall_through: [busy]\n        busy_wait: 5s"
    )
    tier = parse_config(text).config.routers["r"].tiers[0]
    assert tier.fall_through == ["unavailable", "busy"]
    assert tier.busy_wait == 5

    text = minimal_yaml.replace("- upstreams: [a]", "- upstreams: [a]\n        busy_wait: 5s")
    assert any("busy_wait" in p for p in problems_for(text))


def test_kind_accepts_string_or_list(minimal_yaml):
    text = minimal_yaml.replace("router: r", "router: r\n    kind: embedding")
    assert parse_config(text).config.models[0].kind == ["embedding"]
    text = minimal_yaml.replace("router: r", "router: r\n    kind: [chat, embedding]")
    assert parse_config(text).config.models[0].kind == ["chat", "embedding"]
    assert parse_config(minimal_yaml).config.models[0].kind is None


def test_anthropic_upstream_defaults():
    text = """
upstreams:
  - { name: claude, type: anthropic, api_key: k, max_concurrent: 4 }
routers:
  r: { tiers: [ { upstreams: [claude] } ] }
models:
  - { name: sonnet, router: r, members: [claude] }
"""
    up = parse_config(text).config.upstreams[0]
    assert up.base_url == "https://api.anthropic.com"
    assert up.anthropic_version == "2023-06-01"
    assert up.default_max_tokens == 4096


def test_anthropic_only_fields_rejected_elsewhere(minimal_yaml):
    text = minimal_yaml.replace(
        "max_concurrent: 1 }", "max_concurrent: 1, default_max_tokens: 10 }", 1
    )
    assert any("only apply to type: anthropic" in p for p in problems_for(text))


def test_unknown_fields_are_errors(minimal_yaml):
    problems = problems_for(minimal_yaml + "\nbogus: 1\n")
    assert any("bogus" in p for p in problems)
    problems = problems_for(
        minimal_yaml.replace("max_concurrent: 1", "max_concurrent: 1, colour: red", 1)
    )
    assert any("upstreams[0].colour" in p for p in problems)


def test_max_concurrent_is_required_and_positive(minimal_yaml):
    problems = problems_for(minimal_yaml.replace("max_concurrent: 1", "max_concurrent: 0", 1))
    assert any("upstreams[0].max_concurrent" in p for p in problems)
    problems = problems_for(minimal_yaml.replace(", max_concurrent: 1", "", 1))
    assert any("upstreams[0].max_concurrent" in p for p in problems)


def test_cross_reference_errors_are_all_reported(minimal_yaml):
    text = (
        minimal_yaml.replace("router: r", "router: nope").replace(
            "- upstreams: [b]", "- upstreams: [ghost]"
        )
        + "\nkeys:\n  - { name: k, key: 'abcdefghijklmnopqrst', models: [missing] }\n"
    )
    problems = problems_for(text)
    assert any("unknown router 'nope'" in p for p in problems)
    assert any("unknown upstream 'ghost'" in p for p in problems)
    assert any("unknown model group 'missing'" in p for p in problems)


def test_duplicate_names_and_member_conflicts(minimal_yaml):
    dup_upstream = minimal_yaml.replace(
        "routers:",
        '  - { name: a, type: openai, base_url: "http://x/v1", max_concurrent: 1 }\nrouters:',
    )
    assert any("duplicate upstream name 'a'" in p for p in problems_for(dup_upstream))

    dup_member = minimal_yaml.replace("members: [a, b]", "members: [a, a]")
    assert any("more than one member on upstream 'a'" in p for p in problems_for(dup_member))

    twice = minimal_yaml.replace("- upstreams: [b]", "- upstreams: [a, b]")
    assert any("appears in more than one tier" in p for p in problems_for(twice))


def test_member_model_must_be_in_upstream_allow_list(minimal_yaml):
    text = minimal_yaml.replace("max_concurrent: 1 }", 'max_concurrent: 1, models: ["x"] }', 1)
    assert any("allow-list" in p for p in problems_for(text))
    ok = text.replace("members: [a, b]", 'members: ["a/x", b]')
    parse_config(ok)


def test_admin_non_loopback_requires_allow_remote(minimal_yaml):
    text = minimal_yaml + "\nadmin: { host: 0.0.0.0 }\n"
    assert any("allow_remote" in p for p in problems_for(text))
    parse_config(minimal_yaml + "\nadmin: { host: 0.0.0.0, allow_remote: true }\n")
    parse_config(minimal_yaml + "\nadmin: { host: 0.0.0.0, socket: /tmp/a.sock }\n")
    parse_config(minimal_yaml + "\nadmin: { host: 0.0.0.0, enabled: false }\n")


def test_stats_tiers(minimal_yaml):
    default = parse_config(minimal_yaml).config.stats.tiers
    assert [(t.bucket, t.retention) for t in default] == [(3600, 30 * 86400), (86400, 365 * 86400)]
    text = "stats: { tiers: [ { bucket: 1h, retention: 1w }, { bucket: 1d, retention: 1y } ] }"
    tiers = parse_config(minimal_yaml + "\n" + text + "\n").config.stats.tiers
    assert [(t.bucket, t.retention) for t in tiers] == [(3600, 604800), (86400, 365 * 86400)]

    def stats_problems(tiers: str) -> list[str]:
        return problems_for(minimal_yaml + f"\nstats: {{ tiers: [ {tiers} ] }}\n")

    assert any("buckets" in p for p in stats_problems("{ bucket: 1s, retention: 30d }"))
    assert any("at least one bucket" in p for p in stats_problems("{ bucket: 1d, retention: 1h }"))
    finest_first = "{ bucket: 1d, retention: 30d }, { bucket: 1h, retention: 7d }"
    assert any("finest bucket first" in p for p in stats_problems(finest_first))
    shorter = "{ bucket: 1h, retention: 30d }, { bucket: 1d, retention: 7d }"
    assert any("longer than the finer" in p for p in stats_problems(shorter))
    assert problems_for(minimal_yaml + "\nstats: { tiers: [] }\n")
    assert problems_for(minimal_yaml + "\nstats: { bucket: 1h, retention: 30d }\n")  # old form


def test_week_and_year_durations():
    assert parse_duration("2w") == 14 * 86400 and parse_duration("1y") == 365 * 86400


def test_key_formats(minimal_yaml):
    bad = minimal_yaml + "\nkeys:\n  - { name: k, key: 'sha256:abc' }\n"
    assert any("64 lowercase hex" in p for p in problems_for(bad))
    good = minimal_yaml + f"\nkeys:\n  - {{ name: k, key: 'sha256:{'a' * 64}' }}\n"
    assert parse_config(good).config.keys[0].priority == 10
    same = (
        minimal_yaml
        + "\nkeys:\n  - { name: k1, key: x1234567890123456 }\n  - { name: k2, key: x1234567890123456 }\n"
    )
    assert any("share the same secret" in p for p in problems_for(same))


def test_bad_tokenizer_spec(minimal_yaml):
    text = minimal_yaml.replace(
        "max_concurrent: 1 }", "max_concurrent: 1, tokenizer: tiktoken:o200k }", 1
    )
    assert any("tokenizer" in p for p in problems_for(text))


def test_invalid_yaml_and_wrong_top_level():
    assert any("invalid YAML" in p for p in problems_for("upstreams: [unclosed"))
    assert any("mapping" in p for p in problems_for("- a\n- b\n"))
    assert any("mapping" in p for p in problems_for(""))


def test_env_and_file_interpolation(minimal_yaml, tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("from-file\n")
    text = minimal_yaml.replace(
        "max_concurrent: 1 }", f"max_concurrent: 1, api_key: '${{TOKEN}}-${{file:{secret}}}' }}", 1
    )
    cfg = parse_config(text, env={"TOKEN": "abc"}).config
    assert cfg.upstreams[0].api_key == "abc-from-file"


def test_interpolation_errors_name_the_problem_but_not_values(minimal_yaml):
    text = minimal_yaml.replace("max_concurrent: 1 }", "max_concurrent: 1, api_key: '${NOPE}' }", 1)
    problems = problems_for(text, env={})
    assert problems == [
        "upstreams.yaml: upstreams[0].api_key: environment variable NOPE is not set"
    ]

    text = minimal_yaml.replace(
        "max_concurrent: 1 }", "max_concurrent: 1, api_key: '${file:/no/such}' }", 1
    )
    assert any("cannot read secret file" in p for p in problems_for(text))

    text = minimal_yaml.replace("max_concurrent: 1 }", "max_concurrent: 1, api_key: '${a b}' }", 1)
    assert any("invalid reference" in p for p in problems_for(text))


def test_dollar_escape_gives_literal(minimal_yaml):
    text = minimal_yaml.replace(
        "max_concurrent: 1 }", "max_concurrent: 1, api_key: 'pa$${ss}' }", 1
    )
    assert parse_config(text, env={}).config.upstreams[0].api_key == "pa${ss}"


def test_validation_errors_never_echo_secret_input(minimal_yaml):
    text = minimal_yaml.replace(
        "max_concurrent: 1 }", "max_concurrent: nope, api_key: 'super-secret-value' }", 1
    )
    joined = "\n".join(problems_for(text))
    assert "super-secret-value" not in joined


def test_warnings(minimal_yaml):
    cfg = (
        minimal_yaml
        + "\nadmin: { enabled: false, allow_config_edit: true }\nserver: { host: 0.0.0.0 }\n"
    )
    cfg += "keys:\n  - { name: loud, key: short, capture_bodies: true }\n"
    warnings = parse_config(cfg).warnings
    text = "\n".join(warnings)
    assert "shorter than 16" in text
    assert "capture_bodies enabled but the admin listener is disabled" in text
    assert "allow_config_edit is set but the admin listener is disabled" in text

    no_keys = parse_config(minimal_yaml).warnings
    assert any("every request is refused with 401" in w for w in no_keys)
    open_key = parse_config(
        minimal_yaml + 'server: { host: 0.0.0.0 }\nkeys: [ { name: guest, key: "" } ]\n'
    ).warnings
    assert any("key 'guest' is open" in w and "0.0.0.0:4000" in w for w in open_key)
    assert not any("every request is refused" in w for w in open_key)


def test_structural_warnings():
    text = """
upstreams:
  - { name: a, type: openai, base_url: "http://a/v1", max_concurrent: 1 }
  - { name: b, type: openai, base_url: "http://b/v1", max_concurrent: 1 }
  - { name: unused, type: openai, base_url: "http://u/v1", max_concurrent: 1, paused: true }
routers:
  r: { tiers: [ { upstreams: [a] } ], session_affinity: { enabled: true } }
  orphan: { tiers: [ { upstreams: [a] } ] }
models:
  - { name: m, router: r, members: [a, b] }
"""
    warnings = "\n".join(parse_config(text, env={}).warnings)
    assert "router 'orphan' is not used" in warnings
    assert "member on upstream 'b' is never used" in warnings
    assert "session_affinity is enabled but every tier has a single upstream" in warnings
    assert "upstream 'unused' is not a member of any model group" in warnings
    assert "upstream 'unused' is paused" in warnings


# ------------------------------------------------------------ the config directory


def test_the_config_is_a_directory_of_files_one_per_section(tmp_path, minimal_yaml):
    directory = write_config(tmp_path / "config", minimal_yaml + "server: { port: 4321 }\n")
    assert sorted(p.name for p in directory.iterdir()) == [
        "models.yaml",
        "routers.yaml",
        "server.yaml",
        "upstreams.yaml",
    ]
    loaded = load_config(directory)
    assert loaded.config.server.port == 4321 and loaded.directory == directory.resolve()
    assert set(loaded.texts) == {"models", "routers", "server", "upstreams"}


def test_empty_or_missing_optional_files_mean_defaults(tmp_path, minimal_yaml):
    directory = write_config(tmp_path / "config", minimal_yaml)
    (directory / "keys.yaml").write_text("# nothing here yet\n")
    (directory / "admin.yaml").write_text("admin:\n")
    loaded = load_config(directory)
    assert loaded.config.keys == [] and loaded.config.admin.enabled


def test_a_file_must_hold_only_its_own_section(tmp_path, minimal_yaml):
    directory = write_config(tmp_path / "config", minimal_yaml)
    (directory / "models.yaml").write_text("upstreams: []\n")
    with pytest.raises(ConfigError) as exc:
        load_config(directory)
    assert "models.yaml: unexpected top-level key 'upstreams'; this file holds `models:`" in (
        exc.value.problems
    )


def test_problems_name_the_file_they_are_in(tmp_path, minimal_yaml):
    directory = write_config(tmp_path / "config", minimal_yaml)
    keys = directory / "keys.yaml"
    keys.write_text("keys: [ { name: k } ]\n")
    with pytest.raises(ConfigError) as exc:
        load_config(directory)
    assert any(p.startswith("keys.yaml: keys[0].key") for p in exc.value.problems)

    keys.unlink()
    (directory / "routers.yaml").write_text(
        "routers: { r: { tiers: [ { upstreams: [ghost] } ] } }\n"
    )
    with pytest.raises(ConfigError) as exc:
        load_config(directory)
    assert any(p.startswith("routers.yaml: routers.r") for p in exc.value.problems)


def test_misspelt_files_are_called_out_not_silently_ignored(tmp_path, minimal_yaml):
    directory = write_config(tmp_path / "config", minimal_yaml)
    (directory / "upstream.yaml").write_text("upstreams: []\n")
    (directory / "keys.yml").write_text("keys: []\n")
    warnings = load_config(directory).warnings
    assert any(w.startswith("upstream.yaml: ignored") for w in warnings)
    assert any(w.startswith("keys.yml: ignored") for w in warnings)


def test_allow_config_edit_is_a_flag_or_a_list_of_files(minimal_yaml):
    def editable(setting: str) -> set[str]:
        return set(
            parse_config(
                minimal_yaml + f"admin: {{ allow_config_edit: {setting} }}\n"
            ).config.admin.editable_files()
        )

    assert editable("false") == set()
    assert editable("true") == {
        "server",
        "stats",
        "adapters",
        "response_pins",
        "upstreams",
        "routers",
        "models",
        "keys",
    }
    assert editable("[upstreams, keys]") == {"upstreams", "keys"}
    assert "admin" in editable("[admin]")
    assert any(
        "includes admin" in w
        for w in parse_config(minimal_yaml + "admin: { allow_config_edit: [admin] }\n").warnings
    )
    problems = problems_for(minimal_yaml + "admin: { allow_config_edit: [nope] }\n")
    assert any("allow_config_edit" in p for p in problems)


def test_key_prefix_defaults_and_is_validated(minimal_yaml):
    assert parse_config(minimal_yaml).config.admin.key_prefix == "sk-attorouter-"
    assert (
        parse_config(minimal_yaml + "admin: { key_prefix: lab- }\n").config.admin.key_prefix
        == "lab-"
    )
    assert problems_for(minimal_yaml + "admin: { key_prefix: 'no spaces' }\n")


def test_an_open_key_is_explicit_only_and_there_can_be_just_one(minimal_yaml, monkeypatch):
    two = 'keys: [ { name: a, key: "" }, { name: b, key: "" } ]\n'
    assert any("only one key may be open" in p for p in problems_for(minimal_yaml + two))
    # an env var or file that turns out empty must not silently open access
    one = "keys: [ { name: a, key: '${EMPTY_ONE}' } ]\n"
    assert any(
        "EMPTY_ONE is empty" in p for p in problems_for(minimal_yaml + one, env={"EMPTY_ONE": ""})
    )
    assert (
        parse_config(minimal_yaml + one, env={"EMPTY_ONE": "s3cret-value-123456"})
        .config.keys[0]
        .key
    )
    assert parse_config(minimal_yaml + 'keys: [ { name: a, key: "" } ]\n').config.keys[0].is_open
