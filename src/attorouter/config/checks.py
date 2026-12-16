"""Non-fatal config observations (warnings) and checks that touch the filesystem."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path

from .schema import Config, is_loopback


def warnings_for(cfg: Config) -> list[str]:
    """Things that are valid but probably not what you meant."""
    out: list[str] = []

    if not cfg.upstreams:
        editable = cfg.admin.enabled and "upstreams" in cfg.admin.editable_files()
        out.append(
            "no upstreams are configured, so every request will fail"
            + (
                "; add one on the Manage page"
                if editable
                else " (add them to upstreams.yaml, or enable UI editing with "
                "admin.allow_config_edit)"
            )
        )

    if not cfg.keys:
        out.append(
            "no access keys are configured, so every request is refused with 401; add a key "
            '(keys.yaml or the Manage page), or an open one (`key: ""`) to allow '
            "unauthenticated access"
        )
    for key in cfg.keys:
        if key.is_open:
            where = (
                f"anyone who can reach {cfg.server.host}:{cfg.server.port}"
                if not is_loopback(cfg.server.host)
                else "any local process"
            )
            out.append(f"key {key.name!r} is open (empty secret): {where} can use it without a key")
        elif not key.key.startswith("sha256:") and len(key.key) < 16:
            out.append(f"key {key.name!r}: the secret is shorter than 16 characters")
        if key.capture_bodies and not cfg.admin.enabled:
            out.append(
                f"key {key.name!r} has capture_bodies enabled but the admin listener is "
                "disabled, so it has no effect"
            )
    if "admin" in cfg.admin.editable_files():
        out.append(
            "admin.allow_config_edit includes admin: the admin API can then change its own "
            "permissions (allowed hosts, which files are editable)"
        )
    if not cfg.admin.enabled and cfg.admin.allow_config_edit:
        out.append("admin.allow_config_edit is set but the admin listener is disabled")

    groups_by_router: dict[str, list] = {}
    for group in cfg.models:
        groups_by_router.setdefault(group.router, []).append(group)

    used_upstreams: set[str] = set()
    for router_name, router in cfg.routers.items():
        groups = groups_by_router.get(router_name, [])
        if not groups:
            out.append(f"router {router_name!r} is not used by any model group")
            continue
        tier_upstreams = {u for tier in router.tiers for u in tier.upstreams}
        member_upstreams = {m.upstream for g in groups for m in g.members}
        used_upstreams |= member_upstreams
        for up in sorted(tier_upstreams - member_upstreams):
            out.append(
                f"router {router_name!r}: upstream {up!r} serves none of the model groups "
                "that use this router"
            )
        for group in groups:
            for member in group.members:
                if member.upstream not in tier_upstreams:
                    out.append(
                        f"model group {group.name!r}: member on upstream {member.upstream!r} is "
                        f"never used because router {router_name!r} has no tier containing it"
                    )
        if router.session_affinity.enabled and all(len(t.upstreams) == 1 for t in router.tiers):
            out.append(
                f"router {router_name!r}: session_affinity is enabled but every tier has a "
                "single upstream, so it has nothing to choose between"
            )

    for upstream in cfg.upstreams:
        if upstream.name not in used_upstreams:
            out.append(f"upstream {upstream.name!r} is not a member of any model group")
        if upstream.paused:
            out.append(f"upstream {upstream.name!r} is paused in the config")
        if upstream.slot_pinning and upstream.max_concurrent == 1:
            out.append(
                f"upstream {upstream.name!r}: slot_pinning has nothing to choose between with "
                "max_concurrent: 1 (set it to the server's --parallel)"
            )
    return out


def runtime_problems(
    cfg: Config,
    resolve_path: Callable[[Path | str], Path],
) -> list[str]:
    """Errors that need the filesystem or installed packages to detect."""
    problems: list[str] = []
    tokenizers: dict[str, str] = {}
    for upstream in cfg.upstreams:
        tokenizers[f"upstream {upstream.name!r}"] = upstream.tokenizer
    for group in cfg.models:
        for member in group.members:
            if member.tokenizer:
                tokenizers[f"model group {group.name!r} member {member.upstream!r}"] = (
                    member.tokenizer
                )

    checked: set[str] = set()
    for where, spec in tokenizers.items():
        if not spec.startswith("hf:") or spec in checked:
            continue
        checked.add(spec)
        if importlib.util.find_spec("tokenizers") is None:
            problems.append(
                f"{where}: tokenizer {spec!r} needs the optional extra: "
                "pip install 'attorouter[tokenizers]'"
            )
            continue
        path = resolve_path(spec[3:])
        if not path.is_file():
            problems.append(f"{where}: tokenizer file {str(path)!r} does not exist")
    return problems
