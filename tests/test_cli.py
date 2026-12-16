import io
from importlib.metadata import version

import pytest

from attorouter import __version__
from attorouter.cli import main
from attorouter.security import hash_key, verify_key

from .conftest import EXAMPLE, MINIMAL
from .support import write_config


def test_check_ok(example_env, capsys):
    assert main(["check", "-c", str(EXAMPLE)]) == 0
    out = capsys.readouterr().out
    assert "OK" in out
    assert "llama-70b" in out
    assert "tier 1 [select=first, spills when busy after 5s]" in out


def test_check_reports_every_problem(tmp_path, capsys):
    cfg = write_config(
        tmp_path / "config",
        MINIMAL.replace("router: r", "router: nope").replace(
            "- upstreams: [b]", "- upstreams: [ghost]"
        ),
    )
    assert main(["check", "-c", str(cfg)]) == 1
    err = capsys.readouterr().err
    assert "unknown router 'nope'" in err
    assert "unknown upstream 'ghost'" in err


def test_check_missing_file_and_missing_env(tmp_path, capsys, monkeypatch):
    assert main(["check", "-c", str(tmp_path / "nope")]) == 1
    assert "does not exist" in capsys.readouterr().err

    single = tmp_path / "config.yaml"
    single.write_text(MINIMAL)
    assert main(["check", "-c", str(single)]) == 1
    assert "is a file; the config is a directory" in capsys.readouterr().err

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert main(["check", "-c", str(EXAMPLE)]) == 1
    assert "OPENAI_API_KEY is not set" in capsys.readouterr().err


def test_check_flags_missing_tokenizer_file(tmp_path, capsys):
    cfg = write_config(
        tmp_path / "config",
        MINIMAL.replace("max_concurrent: 1 }", "max_concurrent: 1, tokenizer: 'hf:tok.json' }", 1),
    )
    assert main(["check", "-c", str(cfg)]) == 1
    err = capsys.readouterr().err
    assert "tokenizer" in err


def test_hash_key_from_stdin(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("my-secret-key-12345\n"))
    assert main(["hash-key"]) == 0
    printed = capsys.readouterr().out.strip()
    assert printed == hash_key("my-secret-key-12345")
    assert verify_key("my-secret-key-12345", printed)


def test_hash_key_rejects_empty(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))
    assert main(["hash-key"]) == 1


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "attorouter" in capsys.readouterr().out


def test_package_version_matches_distribution_metadata():
    assert __version__ == version("attorouter")
