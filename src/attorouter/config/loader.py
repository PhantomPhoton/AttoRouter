"""Load, interpolate and validate the config directory (``upstreams.yaml``, ``keys.yaml``, ...)."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from .checks import warnings_for
from .schema import CONFIG_FILES, Config


class ConfigError(Exception):
    """The config could not be loaded. ``problems`` is a list of readable messages."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("\n".join(problems))


@dataclass
class LoadedConfig:
    config: Config
    source: str
    base_dir: Path
    warnings: list[str] = field(default_factory=list)
    #: the config directory when loaded from disk (hot reload and UI edits need it)
    directory: Path | None = None
    #: section -> the file's text as read, for the files that exist
    texts: dict[str, str] = field(default_factory=dict)

    def resolve_path(self, path: Path | str) -> Path:
        """Resolve a path from the config relative to the config directory."""
        p = Path(path).expanduser()
        return p if p.is_absolute() else self.base_dir / p


# ------------------------------------------------------------ interpolation

_REFERENCE = re.compile(r"\$\{\s*([^}]*?)\s*\}")
_ESCAPED = "$${"
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_EMPTY_SECRET = (
    "an access key with no secret allows unauthenticated access, "
    'so write `key: ""` explicitly if you want that'
)
_ACCESS_KEY = re.compile(r"^keys\[\d+\]\.key$")


def _interpolate_string(value: str, where: str, env: Mapping[str, str], problems: list[str]) -> str:
    if "${" not in value:
        return value
    # "$${" is an escape for a literal "${".
    parts = value.split(_ESCAPED)
    resolved = [
        _REFERENCE.sub(lambda m: _resolve(m.group(1), where, env, problems), p) for p in parts
    ]
    return "${".join(resolved)


def _resolve(ref: str, where: str, env: Mapping[str, str], problems: list[str]) -> str:
    if ref.startswith("file:"):
        path = Path(ref[len("file:") :].strip())
        try:
            secret = path.read_text().rstrip("\r\n")
        except OSError as exc:
            problems.append(f"{where}: cannot read secret file {str(path)!r}: {exc.strerror}")
            return ""
        if secret == "" and _ACCESS_KEY.match(where):
            problems.append(f"{where}: secret file {str(path)!r} is empty; {_EMPTY_SECRET}")
        return secret
    if _ENV_NAME.match(ref):
        if ref not in env:
            problems.append(f"{where}: environment variable {ref} is not set")
            return ""
        if env[ref] == "" and _ACCESS_KEY.match(where):
            problems.append(f"{where}: environment variable {ref} is empty; {_EMPTY_SECRET}")
        return env[ref]
    problems.append(f"{where}: invalid reference '${{{ref}}}'; use ${{ENV_VAR}} or ${{file:/path}}")
    return ""


def interpolate(data: Any, env: Mapping[str, str], problems: list[str], where: str = "") -> Any:
    """Replace ``${ENV}`` and ``${file:/path}`` references anywhere in the document."""
    if isinstance(data, str):
        return _interpolate_string(data, where or "<root>", env, problems)
    if isinstance(data, list):
        return [interpolate(v, env, problems, f"{where}[{i}]") for i, v in enumerate(data)]
    if isinstance(data, dict):
        return {
            k: interpolate(v, env, problems, f"{where}.{k}" if where else str(k))
            for k, v in data.items()
        }
    return data


# --------------------------------------------------------------- validation


def _format_loc(loc: tuple[int | str, ...]) -> str:
    out = ""
    for part in loc:
        out += f"[{part}]" if isinstance(part, int) else (f".{part}" if out else str(part))
    return out


def format_validation_error(exc: ValidationError) -> list[str]:
    """Readable problems for a pydantic error. Never includes the offending input value."""
    problems: list[str] = []
    for err in exc.errors(include_input=False, include_url=False):
        msg = err["msg"].removeprefix("Value error, ")
        loc = _format_loc(tuple(err["loc"]))
        for line in msg.splitlines():
            problems.append(f"{loc}: {line}" if loc and not line.startswith(loc) else line)
    return problems


def file_name(section: str) -> str:
    return f"{section}.yaml"


def _in_file(problem: str) -> str:
    """Name the file a problem comes from: ``upstreams[0].type: ...`` -> ``upstreams.yaml: ...``."""
    match = re.match(r"[A-Za-z_]+", problem)
    if match and match.group() in CONFIG_FILES and problem[match.end() : match.end() + 1] in ".[:":
        return f"{file_name(match.group())}: {problem}"
    return problem


def _finish(
    data: dict[str, Any],
    *,
    source: str,
    base_dir: Path,
    env: Mapping[str, str] | None,
    directory: Path | None = None,
    texts: dict[str, str] | None = None,
    extra_warnings: list[str] | None = None,
) -> LoadedConfig:
    problems: list[str] = []
    data = interpolate(data, os.environ if env is None else env, problems)
    if problems:
        raise ConfigError([_in_file(p) for p in problems])
    try:
        config = Config.model_validate(data)
    except ValidationError as exc:
        raise ConfigError([_in_file(p) for p in format_validation_error(exc)]) from exc
    loaded = LoadedConfig(
        config=config,
        source=source,
        base_dir=base_dir,
        directory=directory,
        texts=dict(texts or {}),
    )
    loaded.warnings = [*(extra_warnings or []), *warnings_for(config)]
    return loaded


def _yaml_error(label: str, exc: YAMLError) -> str:
    first = str(exc).strip().splitlines()
    return f"{label}: invalid YAML: {' '.join(s.strip() for s in first[:4])}"


def parse_config(
    text: str,
    *,
    source: str = "<string>",
    base_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> LoadedConfig:
    """Parse and validate one YAML document holding every section. (The config on disk is a
    directory of files, see :func:`load_config`; this is for tests and embedding.) Raises
    :class:`ConfigError` listing every problem found."""
    try:
        data = YAML(typ="safe").load(text)
    except YAMLError as exc:
        raise ConfigError([_yaml_error(source, exc)]) from exc
    if not isinstance(data, dict):
        raise ConfigError([f"{source}: the top level must be a mapping"])
    return _finish(data, source=source, base_dir=base_dir or Path.cwd(), env=env)


def parse_files(
    texts: Mapping[str, str],
    *,
    directory: Path,
    env: Mapping[str, str] | None = None,
    extra_warnings: list[str] | None = None,
) -> LoadedConfig:
    """Validate a set of files (``section -> text``) as one config. Each file holds only its
    own top-level key (``upstreams.yaml`` starts with ``upstreams:``); an empty file is the
    same as no file."""
    problems: list[str] = []
    data: dict[str, Any] = {}
    for section in CONFIG_FILES:
        if section not in texts:
            continue
        label = file_name(section)
        try:
            doc = YAML(typ="safe").load(texts[section])
        except YAMLError as exc:
            problems.append(_yaml_error(label, exc))
            continue
        if doc is None:
            continue
        if not isinstance(doc, dict):
            problems.append(f"{label}: the top level must be a mapping with the key `{section}:`")
            continue
        for key in doc:
            if key != section:
                problems.append(
                    f"{label}: unexpected top-level key {key!r}; this file holds `{section}:`"
                )
        if doc.get(section) is not None:
            data[section] = doc[section]
    if problems:
        raise ConfigError(problems)
    return _finish(
        data,
        source=str(directory),
        base_dir=directory,
        env=env,
        directory=directory,
        texts=dict(texts),
        extra_warnings=extra_warnings,
    )


def read_texts(directory: Path) -> tuple[dict[str, str], list[str]]:
    """The config files that exist in ``directory`` (``section -> text``), and warnings about
    other YAML files there that would be ignored (usually a misspelt name)."""
    texts: dict[str, str] = {}
    for section in CONFIG_FILES:
        path = directory / file_name(section)
        try:
            texts[section] = path.read_text()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise ConfigError([f"cannot read {str(path)!r}: {exc.strerror}"]) from exc
    expected = {file_name(s) for s in CONFIG_FILES}
    warnings = [
        f"{p.name}: ignored (the config files are {', '.join(sorted(expected))})"
        for p in sorted(directory.iterdir())
        if p.suffix in (".yaml", ".yml") and p.name not in expected and not p.name.startswith(".")
    ]
    return texts, warnings


def load_config(path: Path | str, *, env: Mapping[str, str] | None = None) -> LoadedConfig:
    """Load the config directory from disk."""
    directory = Path(path)
    if not directory.exists():
        raise ConfigError([f"config directory {str(directory)!r} does not exist"])
    if not directory.is_dir():
        raise ConfigError(
            [
                f"{str(directory)!r} is a file; the config is a directory of files "
                f"({', '.join(file_name(s) for s in CONFIG_FILES)})"
            ]
        )
    directory = directory.resolve()
    texts, warnings = read_texts(directory)
    return parse_files(texts, directory=directory, env=env, extra_warnings=warnings)
