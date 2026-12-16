"""The admin listener's ASGI app (UI and /admin API)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import secrets
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from .. import __version__
from ..config import (
    ConfigError,
    LoadedConfig,
    file_name,
    parse_files,
    read_texts,
    writer,
)
from ..config.schema import CONFIG_FILES, AccessKey
from ..config.types import parse_duration
from ..core import Runtime
from ..core.capabilities import CAPABILITIES
from ..core.context import Assessment
from ..core.explain import explain_route
from ..core.modellist import ListError, list_models
from ..core.runtime import check_candidate
from ..security import hash_key
from .forms import FORMS
from .guard import AdminGuard

MAX_CONFIG_BYTES = 1024 * 1024
UI_DIR = Path(__file__).parent / "ui"


KEY_FIELDS = (
    "priority",
    "models",
    "max_concurrent",
    "rate_limit",
    "capture_bodies",
    "enabled",
)


def error(message: str, status: int, **extra: Any) -> JSONResponse:
    return JSONResponse({"error": message, **extra}, status_code=status)


def create_admin_app(loaded: LoadedConfig, runtime: Runtime | None = None) -> AdminGuard:
    runtime = runtime or Runtime(loaded)
    app = FastAPI(title="AttoRouter admin", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.runtime = runtime

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    def config_dir() -> Path | None:
        return runtime.loaded.directory

    def section_file(section: str) -> Path:
        directory = config_dir()
        assert directory is not None
        return directory / file_name(section)

    def edit_refused(section: str, hint: str | None = None) -> JSONResponse | None:
        """None if ``<section>.yaml`` may be edited from the API right now, else the error."""
        extra = {"hint": hint} if hint else {}
        name = file_name(section)
        if section not in runtime.config.admin.editable_files():
            return error(
                f"editing {name} from the admin API is not enabled (admin.allow_config_edit)",
                403,
                **extra,
            )
        if config_dir() is None:
            return error("the config was not loaded from a directory", 409, **extra)
        if not writer.is_writable(section_file(section)):
            return error(f"{name} is not writable", 409, **extra)
        return None

    def editable(section: str) -> bool:
        return edit_refused(section) is None

    @app.get("/admin/state")
    async def state() -> dict[str, object]:
        directory = config_dir()
        return {
            "version": __version__,
            "upstreams": runtime.upstream_views(),
            "models": [g.name for g in runtime.config.models],
            "queue_depth": runtime.scheduler.queue_depth(),
            "reload_problems": runtime.last_reload_problems,
            "config": {
                "directory": str(directory) if directory else None,
                "allow_config_edit": runtime.config.admin.allow_config_edit,
                "files": {section: editable(section) for section in CONFIG_FILES},
                "metrics": runtime.config.admin.metrics,
                "key_prefix": runtime.config.admin.key_prefix,
            },
        }

    # ------------------------------------------------------------------ UI pages

    @app.get("/", include_in_schema=False)
    async def monitor_page() -> FileResponse:
        return FileResponse(UI_DIR / "index.html")

    @app.get("/usage", include_in_schema=False)
    async def usage_page() -> FileResponse:
        return FileResponse(UI_DIR / "usage.html")

    @app.get("/manage", include_in_schema=False)
    async def manage_page() -> FileResponse:
        return FileResponse(UI_DIR / "manage.html")

    app.mount("/static", StaticFiles(directory=UI_DIR), name="static")

    # ---------------------------------------------------------- live monitor (WS)

    @app.websocket("/admin/ws")
    async def monitor_socket(websocket: WebSocket) -> None:
        """A snapshot, then live events. Prompt/response text rides along for requests whose
        key has ``capture_bodies`` enabled, and only while this socket is connected."""
        await websocket.accept()
        monitor = runtime.monitor
        sub = monitor.subscribe()
        await websocket.send_json(monitor.snapshot())

        async def pump() -> None:
            while True:
                event = await sub.queue.get()
                if sub.resync:  # we dropped metadata events: start over from a snapshot
                    sub.resync = False
                    await websocket.send_json(monitor.snapshot())
                if sub.missed:
                    count, sub.missed = sub.missed, 0
                    await websocket.send_json({"type": "bodies.missed", "count": count})
                await websocket.send_json(event)

        sender = asyncio.create_task(pump())
        try:
            while True:
                await websocket.receive_json()  # nothing to act on; this notices a disconnect
                if sender.done():
                    break
        except (WebSocketDisconnect, ValueError, RuntimeError):
            pass
        finally:
            sender.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await sender
            monitor.unsubscribe(sub)

    # ------------------------------------------------------------ usage statistics

    @app.get("/admin/stats")
    async def stats_series(
        by: str = "key",
        metric: str = "total_tokens",
        start: float | None = Query(None, alias="from"),
        end: float | None = Query(None, alias="to"),
        bucket: str | None = None,
    ) -> JSONResponse:
        if runtime.stats is None:
            return JSONResponse({"error": "usage statistics are disabled"}, status_code=404)
        try:
            size = int(parse_duration(bucket)) if bucket else None
            return JSONResponse(runtime.stats.series(by, metric, start, end, size))
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    @app.get("/admin/stats/raw")
    async def stats_raw() -> JSONResponse:
        if runtime.stats is None:
            return JSONResponse({"error": "usage statistics are disabled"}, status_code=404)
        return JSONResponse(runtime.stats.raw())

    # ------------------------------------------------------ editing the config files

    async def apply_edit(fn: Any, *args: Any) -> JSONResponse | None:
        """Run a writer function off the loop, then apply the files. None means success."""
        try:
            await asyncio.to_thread(fn, *args)
        except writer.WriteError as exc:
            return error(str(exc), 500)
        try:
            runtime.reload_from_file()  # apply now rather than waiting for the file watcher
        except ConfigError as exc:
            return error("the config file was updated but is not valid", 422, problems=exc.problems)
        return None

    def known_section(section: str) -> JSONResponse | None:
        if section not in CONFIG_FILES:
            return error(f"the config files are: {', '.join(CONFIG_FILES)}", 404)
        return None

    @app.get("/admin/config")
    async def list_config() -> JSONResponse:
        directory = config_dir()
        if directory is None:
            return error("the config was not loaded from a directory", 409)
        return JSONResponse(
            {
                "directory": str(directory),
                "files": [
                    {
                        "section": section,
                        "name": file_name(section),
                        "exists": section_file(section).exists(),
                        "editable": editable(section),
                    }
                    for section in CONFIG_FILES
                ],
                "problems": runtime.last_reload_problems,
            }
        )

    @app.get("/admin/config/{section}")
    async def get_config(section: str) -> JSONResponse:
        if (bad := known_section(section)) is not None:
            return bad
        if config_dir() is None:
            return error("the config was not loaded from a directory", 409)
        path = section_file(section)
        try:
            text = await asyncio.to_thread(writer.read_text_or_empty, path)
        except writer.WriteError as exc:
            return error(str(exc), 500)
        can_edit = editable(section)
        payload: dict[str, Any] = {
            "section": section,
            "path": str(path),
            "exists": path.exists(),
            "text": text if can_edit else writer.mask_secrets(text),
            "etag": writer.etag_of(text),
            "editable": can_edit,
            "masked": not can_edit,
            "problems": runtime.last_reload_problems,
        }
        if section in writer.SETTINGS_SECTIONS:  # no secrets live in these: the form shows them
            try:
                payload["data"] = writer.get_settings_data(text, section)
            except writer.WriteError as exc:
                return error(str(exc), 500)
        return JSONResponse(payload)

    @app.put("/admin/config/{section}")
    async def put_config(section: str, request: Request) -> JSONResponse:
        """Validate, back up, write atomically, apply. ``etag`` guards against overwriting a
        change someone made to the file since the editor loaded it."""
        if (bad := known_section(section)) is not None:
            return bad
        refused = edit_refused(section)
        if refused is not None:
            return refused
        try:
            payload = await request.json()
        except ValueError:
            return error('send JSON: {"text": ..., "etag": ...}', 400)
        text = payload.get("text") if isinstance(payload, dict) else None
        data = payload.get("data") if isinstance(payload, dict) else None
        current = await asyncio.to_thread(writer.read_text_or_empty, section_file(section))
        if isinstance(data, dict) and section in writer.SETTINGS_SECTIONS:
            # form: change just these settings (null removes one), keep the rest of the file
            try:
                return await save_section(section, writer.put_settings_data(current, section, data))
            except writer.WriteError as exc:
                return error(str(exc), 400)
        if not isinstance(text, str) or len(text) > MAX_CONFIG_BYTES:
            return error("'text' must be the new file as a string (at most 1 MiB)", 400)
        etag = payload.get("etag")
        if etag is not None and etag != writer.etag_of(current):
            return error("the file changed on disk since you loaded it; reload the editor", 409)
        return await save_section(section, text)

    async def candidate_with(
        section: str, text: str
    ) -> tuple[LoadedConfig | None, JSONResponse | None]:
        """The whole config as it would be with ``<section>.yaml`` replaced by ``text``."""
        directory = config_dir()
        assert directory is not None
        try:
            texts, warnings = await asyncio.to_thread(read_texts, directory)
            texts[section] = text
            candidate = parse_files(texts, directory=directory, extra_warnings=warnings)
        except ConfigError as exc:
            return None, error("the config is not valid", 422, problems=exc.problems)
        if problems := check_candidate(candidate):
            return None, error("the config is not valid", 422, problems=problems)
        return candidate, None

    async def save_section(section: str, text: str) -> JSONResponse:
        """Validate the whole config with this file replaced; only then back up, write, apply."""
        candidate, failed = await candidate_with(section, text)
        if failed is not None:
            return failed
        assert candidate is not None
        try:
            backup = await asyncio.to_thread(
                writer.backup_and_write,
                section_file(section),
                text,
                keep=runtime.config.admin.config_backups,
            )
            result = runtime.reload_from_file()
        except writer.WriteError as exc:
            return error(str(exc), 500)
        except ConfigError as exc:  # raced with another edit; the files are the source of truth
            return error("the config is not valid", 422, problems=exc.problems)
        return JSONResponse(
            {
                "ok": True,
                "backup": backup.name if backup else None,
                "applied": result.applied,
                "needs_restart": result.needs_restart,
                "warnings": candidate.warnings,
                "etag": writer.etag_of(text),
            }
        )

    @app.post("/admin/config/{section}/validate")
    async def validate_config(section: str, request: Request) -> JSONResponse:
        """Validate posted YAML as ``<section>.yaml`` without saving or applying it."""
        if (bad := known_section(section)) is not None:
            return bad
        if config_dir() is None:
            return error("the config was not loaded from a directory", 409)
        body = await request.body()
        if len(body) > MAX_CONFIG_BYTES:
            return JSONResponse(
                {"ok": False, "problems": ["the file is too large"]}, status_code=413
            )
        candidate, failed = await candidate_with(section, body.decode("utf-8", errors="replace"))
        if failed is not None:
            return JSONResponse(
                {"ok": False, "problems": json.loads(failed.body)["problems"], "warnings": []}
            )
        assert candidate is not None
        return JSONResponse({"ok": True, "problems": [], "warnings": candidate.warnings})

    # --------------------------------------- upstreams, routers and model groups

    def entity_section(section: str) -> JSONResponse | None:
        if section not in writer.ENTITY_SECTIONS:
            return error(f"sections you can edit here: {', '.join(writer.ENTITY_SECTIONS)}", 404)
        return None

    @app.get("/admin/forms")
    async def form_specs() -> JSONResponse:
        """What the Manage page's add/edit forms contain."""
        return JSONResponse(FORMS)

    @app.get("/admin/entries/{section}/{name:path}")
    async def get_entry(section: str, name: str) -> JSONResponse:
        """One entry as YAML, for the editor (needs editing enabled: it holds literal secrets)."""
        refused = entity_section(section) or edit_refused(section)
        if refused is not None:
            return refused
        try:
            current = await asyncio.to_thread(writer.read_text_or_empty, section_file(section))
            entry = writer.get_entry_text(current, section, name)
        except writer.WriteError as exc:
            return error(str(exc), 500)
        if entry is None:
            return error(f"{section[:-1]} {name!r} was not found", 404)
        data = writer.get_entry_data(current, section, name)
        return JSONResponse({"name": name, "text": entry, "data": data})

    async def change_entry(section: str, mutate: Any) -> JSONResponse:
        refused = entity_section(section) or edit_refused(section)
        if refused is not None:
            return refused
        try:
            current = await asyncio.to_thread(writer.read_text_or_empty, section_file(section))
            text = mutate(current)
        except writer.WriteError as exc:
            return error(str(exc), 400)
        return await save_section(section, text)

    def put_entry(current: str, section: str, name: str, text: Any, data: Any, create: bool) -> str:
        """The file with the entry set, from form ``data`` if sent, else from YAML ``text``."""
        if isinstance(data, dict):
            return writer.put_entry_data(current, section, name, data, create=create)
        return writer.put_entry_text(current, section, name, text, create=create)

    @app.post("/admin/entries/{section}")
    async def create_entry(section: str, request: Request) -> JSONResponse:
        """Add an entry. Send {"name": ..., "text": <YAML of the entry>}."""
        try:
            payload = await request.json()
        except ValueError:
            return error('send JSON: {"name": ..., "text": ...}', 400)
        name = payload.get("name") if isinstance(payload, dict) else None
        text = payload.get("text") if isinstance(payload, dict) else None
        data = payload.get("data") if isinstance(payload, dict) else None
        if (
            not isinstance(name, str)
            or not name
            or not (isinstance(text, str) or isinstance(data, dict))
        ):
            return error("send a 'name' and the entry as 'data' (an object) or 'text' (YAML)", 400)
        return await change_entry(
            section, lambda cur: put_entry(cur, section, name, text, data, True)
        )

    @app.put("/admin/entries/{section}/{name:path}")
    async def replace_entry(section: str, name: str, request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except ValueError:
            return error('send JSON: {"data": {...}} or {"text": "<YAML>"}', 400)
        text = payload.get("text") if isinstance(payload, dict) else None
        data = payload.get("data") if isinstance(payload, dict) else None
        if not (isinstance(text, str) and len(text) <= MAX_CONFIG_BYTES) and not isinstance(
            data, dict
        ):
            return error(
                "send the entry as 'data' (an object) or 'text' (YAML, at most 1 MiB)", 400
            )
        return await change_entry(
            section, lambda cur: put_entry(cur, section, name, text, data, False)
        )

    @app.delete("/admin/entries/{section}/{name:path}")
    async def delete_entry(section: str, name: str) -> JSONResponse:
        """Remove an entry. Refused (with the reasons) if something else still refers to it."""
        return await change_entry(section, lambda cur: writer.delete_entry_text(cur, section, name))

    # ---------------------------------------------------------------- access keys

    def storage_of(name: str) -> str:
        return writer.key_storage_map(runtime.loaded.texts.get("keys", "")).get(name, "plaintext")

    def key_view(key: AccessKey) -> dict[str, Any]:
        return {
            "name": key.name,
            "priority": key.priority,
            "models": key.models,
            "max_concurrent": key.max_concurrent,
            "rate_limit": runtime.limiter.usage(key),
            "capture_bodies": key.capture_bodies,
            "enabled": key.enabled,
            "storage": storage_of(key.name),
            "in_flight": runtime.scheduler.owner_in_flight.get(key.name, 0),
        }

    def find_key(name: str) -> AccessKey | None:
        return next((k for k in runtime.keys if k.name == name), None)

    def check_key(fields: dict[str, Any]) -> AccessKey | JSONResponse:
        """Validate a key's settings the way the config loader would."""
        try:
            key = AccessKey.model_validate(fields)
        except ValidationError as exc:
            problems = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]
            return error("invalid key settings", 400, problems=problems)
        unknown = [m for m in key.models or [] if m not in runtime.groups]
        if unknown:
            return error(f"unknown model group(s): {', '.join(unknown)}", 400)
        return key

    def new_secret(prefix: str | None = None) -> str:
        """A fresh key: ``prefix`` (default ``admin.key_prefix``) plus 256 random bits."""
        return (
            runtime.config.admin.key_prefix if prefix is None else prefix
        ) + secrets.token_urlsafe(32)

    @app.get("/admin/keys")
    async def list_keys() -> list[dict[str, Any]]:
        return [key_view(k) for k in runtime.keys]

    @app.post("/admin/keys")
    async def create_key(request: Request) -> JSONResponse:
        """Make a key. The plaintext is in this response only; the file gets its hash."""
        refused = edit_refused("keys")
        if refused is not None:
            return refused
        payload = await request.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("name"), str):
            return error("send JSON with at least a 'name'", 400)
        if find_key(payload["name"]) is not None:
            return error(f"a key named {payload['name']!r} already exists", 409)
        prefix = payload.get("prefix")
        if prefix is not None and (
            not isinstance(prefix, str)
            or len(prefix) > 32
            or not re.fullmatch(r"[A-Za-z0-9_.-]*", prefix)
        ):
            return error("'prefix' may hold up to 32 letters, digits, '-', '_' or '.'", 400)
        plaintext = new_secret(prefix)
        fields = {k: payload[k] for k in KEY_FIELDS if k in payload}
        checked = check_key({"name": payload["name"], "key": hash_key(plaintext), **fields})
        if isinstance(checked, JSONResponse):
            return checked
        entry = {"name": checked.name, "key": checked.key, **fields}
        failed = await apply_edit(writer.add_key, section_file("keys"), entry)
        if failed is not None:
            return failed
        return JSONResponse({**key_view(checked), "key": plaintext}, status_code=201)

    @app.patch("/admin/keys/{name:path}")
    async def update_key(name: str, request: Request) -> JSONResponse:
        refused = edit_refused("keys")
        if refused is not None:
            return refused
        existing = find_key(name)
        if existing is None:
            return error(f"unknown key {name!r}", 404)
        payload = await request.json()
        changes = {k: payload[k] for k in KEY_FIELDS if isinstance(payload, dict) and k in payload}
        if not changes:
            return error(f"send at least one of: {', '.join(KEY_FIELDS)}", 400)
        merged = {**existing.model_dump(), **changes}
        checked = check_key(merged)
        if isinstance(checked, JSONResponse):
            return checked
        failed = await apply_edit(writer.update_key, section_file("keys"), name, changes)
        if failed is not None:
            return failed
        updated = find_key(name)
        return JSONResponse(key_view(updated or checked))

    @app.delete("/admin/keys/{name:path}")
    async def delete_key(name: str) -> JSONResponse:
        refused = edit_refused("keys")
        if refused is not None:
            return refused
        if find_key(name) is None:
            return error(f"unknown key {name!r}", 404)
        try:
            current = await asyncio.to_thread(writer.read_text_or_empty, section_file("keys"))
            text = writer.remove_key_text(current, name)
        except writer.WriteError as exc:
            return error(str(exc), 400)
        return await save_section("keys", text)

    @app.post("/admin/keys/{name:path}/rotate")
    async def rotate_key(name: str) -> JSONResponse:
        refused = edit_refused("keys")
        if refused is not None:
            return refused
        existing = find_key(name)
        if existing is None:
            return error(f"unknown key {name!r}", 404)
        if existing.is_open:
            return error("this key is open (it has no secret), so there is nothing to rotate", 409)
        if storage_of(name) == "reference":
            return error(
                "this key is read from an environment variable or file; rotate it there", 409
            )
        plaintext = new_secret()
        failed = await apply_edit(
            writer.update_key, section_file("keys"), name, {"key": hash_key(plaintext)}
        )
        if failed is not None:
            return failed
        return JSONResponse({**key_view(find_key(name) or existing), "key": plaintext})

    # --------------------------------------------- routing views, dry-run, sessions

    def member_capabilities(rt: Runtime, group: Any, upstream: str) -> dict[str, list[str]]:
        target = next(t for t in rt.candidates(group) if t.upstream.name == upstream)
        caps = rt.member_capabilities(target)
        return {"yes": sorted(caps.yes), "no": sorted(caps.no)}

    @app.get("/admin/models")
    async def models() -> dict[str, Any]:
        return {
            "models": [
                {
                    "name": g.name,
                    "router": g.router,
                    "kind": g.kind,
                    **{
                        f"capabilities_{key}" if key != "capabilities" else key: value
                        for key, value in runtime.group_capabilities(g).items()
                    },
                    "members": [
                        {
                            "upstream": m.upstream,
                            "model": m.model,
                            "context": runtime.scheduler.context_for(m.upstream, m.context),
                            "capabilities": member_capabilities(runtime, g, m.upstream),
                            "tokenizer": m.tokenizer,
                            "state": runtime.state_of(m.upstream),
                        }
                        for m in g.members
                    ],
                }
                for g in runtime.config.models
            ],
            "routers": {
                name: router.model_dump(mode="json")
                for name, router in runtime.config.routers.items()
            },
        }

    @app.post("/admin/route/dry-run")
    async def dry_run(request: Request) -> JSONResponse:
        """What would the router do with a request like this right now? Changes nothing."""
        payload = await request.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("model"), str):
            return error("send JSON with 'model' (and optionally 'key', 'prompt_tokens')", 400)
        group = runtime.groups.get(payload["model"])
        if group is None:
            return error(f"unknown model {payload['model']!r}", 404)
        check = runtime.config.routers[group.router].context_check
        output = payload.get("output_tokens")
        output = output if isinstance(output, int) and output > 0 else check.default_output
        prompt = payload.get("prompt_tokens")
        assessment = Assessment(output=output)
        wanted = payload.get("require")
        wanted = {c for c in wanted if c in CAPABILITIES} if isinstance(wanted, list) else set()
        runtime.scheduler.require(assessment, group, frozenset(wanted))
        if isinstance(prompt, int) and prompt >= 0:
            for target in runtime.candidates(group):
                room = runtime.scheduler.input_of(target, output)
                if room is None:
                    continue
                need = int(prompt * (1 + check.margin))  # output already reserved in the room
                assessment.needs[target.upstream.name] = need
                if need > room:
                    assessment.too_small[target.upstream.name] = (room, need)
        owner = limit = None
        notes: list[str] = []
        if isinstance(payload.get("key"), str):
            key = find_key(payload["key"])
            if key is None:
                return error(f"unknown key {payload['key']!r}", 404)
            owner, limit = key.name, key.max_concurrent
            if key.models is not None and group.name not in key.models:
                notes.append(f"key {key.name!r} is not allowed to use this model (404 for it)")
            if not key.enabled:
                notes.append(f"key {key.name!r} is disabled (401 for it)")
        result = explain_route(runtime, group, assessment, owner=owner, owner_limit=limit)
        return JSONResponse({**result, "notes": notes})

    @app.get("/admin/sessions")
    async def sessions() -> list[dict[str, Any]]:
        out = []
        for router, group, session, upstream, idle in runtime.scheduler.pins.entries():
            spec = runtime.config.routers.get(router)
            if spec is None or not spec.session_affinity.enabled:
                continue
            if idle > spec.session_affinity.ttl:
                continue
            out.append(
                {
                    "router": router,
                    "model": group,
                    "session": session[:8],
                    "upstream": upstream,
                    "idle_s": round(idle, 1),
                    "expires_in_s": round(spec.session_affinity.ttl - idle, 1),
                }
            )
        return out

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        if not runtime.config.admin.metrics:
            return PlainTextResponse("metrics are disabled (admin.metrics: false)\n", 404)
        return PlainTextResponse(
            runtime.metrics.render(runtime.gauges()),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/admin/upstreams")
    async def upstreams() -> list[dict[str, Any]]:
        return runtime.upstream_views()

    @app.get("/admin/upstreams/{name:path}/models")
    async def upstream_models(name: str) -> JSONResponse:
        """The model names this upstream says it serves (for the model group form's dropdown).
        Asks the server right now; a server that can't answer is a 502 with the reason."""
        upstream, client = runtime.upstreams.get(name), runtime.clients.get(name)
        if upstream is None or client is None:
            return error(f"unknown upstream {name!r}", 404)
        try:
            return JSONResponse({"upstream": name, "models": await list_models(client, upstream)})
        except ListError as exc:
            return error(str(exc), 502)

    async def set_paused(name: str, paused: bool) -> JSONResponse:
        if name not in runtime.upstreams:
            return JSONResponse({"error": f"unknown upstream {name!r}"}, status_code=404)
        hint = f"set `paused: {str(paused).lower()}` on upstream {name!r} in upstreams.yaml"
        refused = edit_refused("upstreams", hint)
        if refused is not None:
            return refused
        failed = await apply_edit(
            writer.set_upstream_paused, section_file("upstreams"), name, paused
        )
        if failed is not None:
            return failed
        return JSONResponse(runtime.upstream_view(name))

    @app.post("/admin/upstreams/{name:path}/pause")
    async def pause(name: str) -> JSONResponse:
        return await set_paused(name, True)

    @app.post("/admin/upstreams/{name:path}/resume")
    async def resume(name: str) -> JSONResponse:
        return await set_paused(name, False)

    return AdminGuard(app, runtime.config.admin.allowed_hosts)
