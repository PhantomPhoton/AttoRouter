"""Edits to the config files (``upstreams.yaml``, ``keys.yaml``, ...) that keep the human's
comments and layout.

Every write is atomic (temp file in the same directory, then rename). Nothing here validates
the result; callers reload the file through the normal path, which does.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
from collections.abc import Callable
from io import StringIO
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.error import YAMLError

MASK = "********"


class WriteError(Exception):
    pass


def _yaml() -> YAML:
    yaml = YAML(typ="rt")
    yaml.preserve_quotes = True
    yaml.width = 4096  # never re-wrap the user's long lines
    return yaml


def etag_of(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def read_text(path: Path) -> str:
    try:
        return path.read_text()
    except OSError as exc:
        raise WriteError(f"cannot read {str(path)!r}: {exc.strerror}") from exc


def is_writable(path: Path) -> bool:
    """Can we replace this file? (Needs the file, if it exists, and its directory to be
    writable; a file that doesn't exist yet can be created in a writable directory.)"""
    if path.exists() and not os.access(path, os.W_OK):
        return False
    return os.access(path.parent, os.W_OK | os.X_OK)


def read_text_or_empty(path: Path) -> str:
    """The file's text, or '' if it doesn't exist (a section with no file yet)."""
    try:
        return path.read_text()
    except FileNotFoundError:
        return ""
    except OSError as exc:
        raise WriteError(f"cannot read {str(path)!r}: {exc.strerror}") from exc


def _replace_atomically(path: Path, write: Callable[[Any], None]) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as tmp:
            write(tmp)
        mode = path.stat().st_mode & 0o7777 if path.exists() else 0o640
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, path)
    except OSError as exc:
        tmp = Path(tmp_name)
        if tmp.exists():
            tmp.unlink()
        raise WriteError(f"cannot write {str(path)!r}: {exc.strerror}") from exc


def _edit(path: Path, mutate: Callable[[Any], None]) -> None:
    """Load as a round-trip document, apply ``mutate``, write it back."""
    yaml = _yaml()
    try:
        data = yaml.load(read_text_or_empty(path))
    except YAMLError as exc:
        raise WriteError(f"{str(path)!r} is not valid YAML: {exc}") from exc
    if data is None:
        data = CommentedMap()
    if not isinstance(data, dict):
        raise WriteError(f"{str(path)!r} does not contain a YAML mapping")
    mutate(data)
    _replace_atomically(path, lambda tmp: yaml.dump(data, tmp))


def set_upstream_paused(path: Path, upstream: str, paused: bool) -> None:
    """Set ``paused`` on one upstream."""

    def mutate(data: Any) -> None:
        entry = _find(data, "upstreams", upstream)
        if entry is None:
            raise WriteError(f"upstream {upstream!r} was not found in {str(path)!r}")
        entry["paused"] = paused

    _edit(path, mutate)


def _find(data: Any, section: str, name: str) -> Any:
    items = data.get(section)
    if not isinstance(items, list):
        return None
    return next((i for i in items if isinstance(i, dict) and i.get("name") == name), None)


# ------------------------------------------------------------------ access keys


def add_key(path: Path, entry: dict[str, Any]) -> None:
    def mutate(data: Any) -> None:
        keys = data.get("keys")
        if not isinstance(keys, list):
            data["keys"] = keys = []
        if _find(data, "keys", entry["name"]) is not None:
            raise WriteError(f"a key named {entry['name']!r} already exists")
        keys.append(entry)

    _edit(path, mutate)


def update_key(path: Path, name: str, changes: dict[str, Any]) -> None:
    """Apply ``changes`` to a key; a value of None removes the field."""

    def mutate(data: Any) -> None:
        entry = _find(data, "keys", name)
        if entry is None:
            raise WriteError(f"key {name!r} was not found in {str(path)!r}")
        for field, value in changes.items():
            if value is None:
                entry.pop(field, None)
            else:
                entry[field] = value

    _edit(path, mutate)


def remove_key_text(config_text: str, name: str) -> str:
    """The config without the key ``name``."""
    data = _load_document(config_text)
    entry = _find(data, "keys", name)
    if entry is None:
        raise WriteError(f"key {name!r} was not found")
    data["keys"].remove(entry)
    return _dump(data)


# ------------------------------------------------- whole entries (upstreams, routers, models)

#: sections the entry editor handles: ``routers`` is a mapping by name, the others are lists
ENTITY_SECTIONS = ("upstreams", "routers", "models")


def _load_document(text: str) -> Any:
    try:
        data = _yaml().load(text)
    except YAMLError as exc:
        raise WriteError(f"the file is not valid YAML: {exc}") from exc
    if data is None:
        return CommentedMap()  # empty file, or only comments
    if not isinstance(data, dict):
        raise WriteError("the file does not contain a YAML mapping")
    return data


def _dump(data: Any) -> str:
    out = StringIO()
    _yaml().dump(data, out)
    return out.getvalue()


def _check_section(section: str) -> None:
    if section not in ENTITY_SECTIONS:
        raise WriteError(
            f"cannot edit {section!r} entries (try one of {', '.join(ENTITY_SECTIONS)})"
        )


def _parse_entry(entry_text: str) -> Any:
    try:
        entry = _yaml().load(entry_text)
    except YAMLError as exc:
        raise WriteError(f"the entry is not valid YAML: {exc}") from exc
    if not isinstance(entry, dict):
        raise WriteError("the entry must be a YAML mapping (key: value lines)")
    return entry


def get_entry_text(config_text: str, section: str, name: str) -> str | None:
    """One upstream / router / model group as YAML (comments inside it kept), or None."""
    _check_section(section)
    data = _load_document(config_text)
    if section == "routers":
        routers = data.get("routers")
        entry = routers.get(name) if isinstance(routers, dict) else None
    else:
        entry = _find(data, section, name)
    if entry is None:
        return None
    _spread_out(entry, in_flow=False)
    return _dump(entry)


def _plain(node: Any) -> Any:
    """A round-trip node as plain dicts, lists and scalars (for JSON)."""
    if isinstance(node, dict):
        return {str(k): _plain(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_plain(v) for v in node]
    if node is None or isinstance(node, bool):
        return node if node is None else bool(node)
    if isinstance(node, int):
        return int(node)
    if isinstance(node, float):
        return float(node)
    if isinstance(node, str):
        return str(node)
    return str(node)


def get_entry_data(config_text: str, section: str, name: str) -> dict[str, Any] | None:
    """One entry as plain data, without its ``name`` (what a form edits), or None."""
    _check_section(section)
    data = _load_document(config_text)
    if section == "routers":
        routers = data.get("routers")
        entry = routers.get(name) if isinstance(routers, dict) else None
    else:
        entry = _find(data, section, name)
    if entry is None:
        return None
    plain = _plain(entry)
    plain.pop("name", None)
    return plain  # type: ignore[no-any-return]


def _prune(value: Any) -> Any:
    """``value`` without ``None`` entries and without mappings left empty by that."""
    if isinstance(value, dict):
        out = {k: _prune(v) for k, v in value.items() if v is not None}
        return {k: v for k, v in out.items() if not (isinstance(v, dict) and not v)}
    if isinstance(value, list):
        return [_prune(v) for v in value]
    return value


def _patch(target: Any, changes: dict[str, Any]) -> None:
    """Apply ``changes`` to a round-trip mapping. ``None`` removes a key; a nested mapping is
    patched in place; whatever the form didn't mention keeps its value and its comments."""
    for key, value in changes.items():
        if value is None:
            target.pop(key, None)
        elif isinstance(value, dict):
            current = target.get(key)
            if isinstance(current, CommentedMap):
                _patch(current, value)
                if not current:
                    del target[key]
            else:
                built = _prune(value)
                if built:
                    target[key] = built
                else:
                    target.pop(key, None)
        else:
            value = _prune(value)
            if key not in target or target[key] != value:
                target[key] = value


def put_entry_data(
    config_text: str, section: str, name: str, data: dict[str, Any], *, create: bool
) -> str:
    """Like :func:`put_entry_text`, but from form data: keys in ``data`` are applied to the
    existing entry (``None`` deletes one), everything else in it is left as the human wrote it."""
    _check_section(section)
    if not isinstance(data, dict):
        raise WriteError("the entry must be a mapping")
    document = _load_document(config_text)
    if section == "routers":
        routers = document.get("routers")
        if not isinstance(routers, dict):
            document["routers"] = routers = {}
        existing = routers.get(name)
        if (existing is not None) == create:
            raise WriteError(
                f"a router named {name!r} already exists"
                if create
                else f"router {name!r} was not found"
            )
        if existing is None:
            routers[name] = _prune(data)
        else:
            _patch(existing, data)
    else:
        if "name" in data and data["name"] not in (None, name):
            raise WriteError(f"the entry's name {data['name']!r} does not match {name!r}")
        data = {k: v for k, v in data.items() if k != "name"}
        items = document.get(section)
        if not isinstance(items, list):
            document[section] = items = []
        existing = _find(document, section, name)
        if (existing is not None) == create:
            kind = section[:-1]
            raise WriteError(
                f"{kind} {name!r} already exists" if create else f"{kind} {name!r} was not found"
            )
        if existing is None:
            entry = CommentedMap(_prune(data))
            entry.insert(0, "name", name)
            items.append(entry)
        else:
            _patch(existing, data)
    return _dump(document)


#: files that hold one settings block under their own name (``server.yaml`` is ``server: {...}``)
SETTINGS_SECTIONS = ("server", "admin", "stats", "adapters", "response_pins")


def _check_settings(section: str) -> None:
    if section not in SETTINGS_SECTIONS:
        raise WriteError(f"{section!r} is not a settings file ({', '.join(SETTINGS_SECTIONS)})")


def get_settings_data(config_text: str, section: str) -> dict[str, Any]:
    """The settings block of ``<section>.yaml`` as plain data ({} if there is none)."""
    _check_settings(section)
    block = _load_document(config_text).get(section)
    return _plain(block) if isinstance(block, dict) else {}  # type: ignore[no-any-return]


def put_settings_data(config_text: str, section: str, data: dict[str, Any]) -> str:
    """The file with ``data`` applied to its settings block (``None`` removes a setting, whatever
    isn't mentioned keeps its value and comments). An emptied block is removed."""
    _check_settings(section)
    if not isinstance(data, dict):
        raise WriteError("the settings must be a mapping")
    document = _load_document(config_text)
    block = document.get(section)
    if not isinstance(block, CommentedMap):
        block = CommentedMap()
        document[section] = block
    _patch(block, data)
    if not block:
        del document[section]
    return _dump(document)


def _spread_out(node: Any, *, in_flow: bool) -> None:
    """Turn `{ a: 1, b: 2 }` mappings into one line per key so they are pleasant to edit
    (lists written inline stay inline; nothing inside an inline list can be spread)."""
    if isinstance(node, CommentedMap):
        if not in_flow:
            node.fa.set_block_style()
        for value in node.values():
            _spread_out(value, in_flow=in_flow)
    elif isinstance(node, CommentedSeq):
        inline = in_flow or bool(node.fa.flow_style())
        for value in node:
            _spread_out(value, in_flow=inline)


def put_entry_text(
    config_text: str, section: str, name: str, entry_text: str, *, create: bool
) -> str:
    """The config with one entry added (``create``) or replaced. The entry's own ``name`` (not
    used for routers, which are keyed by it) must match ``name`` or be left out. Returns the new
    text; validating it is up to the caller."""
    _check_section(section)
    data = _load_document(config_text)
    entry = _parse_entry(entry_text)
    if section == "routers":
        routers = data.get("routers")
        if not isinstance(routers, dict):
            data["routers"] = routers = {}
        if (name in routers) == create:
            raise WriteError(
                f"a router named {name!r} already exists"
                if create
                else f"router {name!r} was not found"
            )
        if "name" in entry:
            raise WriteError("a router's name is its key; leave `name` out")
        routers[name] = entry
    else:
        if "name" in entry and entry["name"] != name:
            raise WriteError(f"the entry's name {entry['name']!r} does not match {name!r}")
        entry.pop("name", None)
        entry = _with_name_first(name, entry)
        items = data.get(section)
        if not isinstance(items, list):
            data[section] = items = []
        existing = _find(data, section, name)
        if (existing is not None) == create:
            raise WriteError(
                f"{section[:-1]} {name!r} already exists"
                if create
                else f"{section[:-1]} {name!r} was not found"
            )
        if existing is None:
            items.append(entry)
        else:
            items[items.index(existing)] = entry
    return _dump(data)


def _with_name_first(name: str, entry: Any) -> Any:
    """``entry`` with ``name`` as its first key (comments on the other keys stay put)."""
    entry.insert(0, "name", name)
    return entry


def delete_entry_text(config_text: str, section: str, name: str) -> str:
    _check_section(section)
    data = _load_document(config_text)
    if section == "routers":
        routers = data.get("routers")
        if not isinstance(routers, dict) or name not in routers:
            raise WriteError(f"router {name!r} was not found")
        del routers[name]
    else:
        entry = _find(data, section, name)
        if entry is None:
            raise WriteError(f"{section[:-1]} {name!r} was not found")
        data[section].remove(entry)
    return _dump(data)


def key_storage(stored: str) -> str:
    """How a key is held in the file: ``sha256`` (hashed), ``reference`` (${...}), ``open`` (no
    secret at all), ``plaintext``."""
    if stored == "":
        return "open"
    if stored.startswith("sha256:"):
        return "sha256"
    return "reference" if "${" in stored else "plaintext"


# ---------------------------------------------------------------- whole-file saves


def backup_and_write(path: Path, text: str, *, keep: int) -> Path | None:
    """Save ``text`` as the new config, first copying the old file to ``<name>.bak.<ts>``
    (when ``keep`` > 0, pruning to the newest ``keep``). Returns the backup's path."""
    backup: Path | None = None
    if keep > 0 and path.exists():
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = path.with_name(f"{path.name}.bak.{stamp}")
        counter = 1
        while backup.exists():
            backup = path.with_name(f"{path.name}.bak.{stamp}-{counter}")
            counter += 1
        try:
            backup.write_text(read_text(path))
            os.chmod(backup, path.stat().st_mode & 0o7777)
        except OSError as exc:
            raise WriteError(
                f"cannot write a backup next to {str(path)!r}: {exc.strerror}"
            ) from exc
    _replace_atomically(path, lambda tmp: tmp.write(text))
    if keep > 0:
        old = sorted(path.parent.glob(f"{path.name}.bak.*"), key=lambda p: p.stat().st_mtime_ns)
        for stale in old[:-keep]:
            stale.unlink(missing_ok=True)
    return backup


def mask_secrets(text: str) -> str:
    """The config with literal secrets replaced (``${ENV}`` references and hashes are kept),
    for the read-only view. Comments and layout survive."""
    yaml = _yaml()
    try:
        data = yaml.load(text)
    except YAMLError:
        return text  # not parseable: show it as is rather than hide the problem
    if not isinstance(data, dict):
        return text

    def literal(value: Any) -> bool:
        return isinstance(value, str) and "${" not in value and not value.startswith("sha256:")

    for upstream in data.get("upstreams") or []:
        if not isinstance(upstream, dict):
            continue
        if literal(upstream.get("api_key")):
            upstream["api_key"] = MASK
        headers = upstream.get("headers")
        if isinstance(headers, dict):
            for header, value in headers.items():
                if literal(value):
                    headers[header] = MASK
    for key in data.get("keys") or []:
        if isinstance(key, dict) and literal(key.get("key")):
            key["key"] = MASK
    out = StringIO()
    yaml.dump(data, out)
    return out.getvalue()


def key_storage_map(raw_text: str) -> dict[str, str]:
    """``name -> storage`` for the keys in the file as written (before ``${...}`` expansion,
    which would make a reference look like plaintext)."""
    try:
        data = _yaml().load(raw_text)
    except YAMLError:
        return {}
    keys = data.get("keys") if isinstance(data, dict) else None
    return {
        k["name"]: key_storage(k["key"])
        for k in keys or []
        if isinstance(k, dict) and isinstance(k.get("name"), str) and isinstance(k.get("key"), str)
    }
