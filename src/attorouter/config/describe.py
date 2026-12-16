"""Human-readable summary of a loaded config, used by ``attorouter check``."""

from __future__ import annotations

from .schema import Config, Member, Tier, Upstream


def _seconds(value: float) -> str:
    for unit, size in (("y", 31536000), ("w", 604800), ("d", 86400), ("h", 3600), ("m", 60)):
        if value >= size and value % size == 0:
            return f"{value / size:g}{unit}"
    return f"{value:g}s"


def _member(member: Member) -> str:
    extra = f", context {member.context}" if member.context else ""
    return f"{member.upstream} -> {member.model}{extra}"


def _tier(tier: Tier) -> str:
    notes = [f"select={tier.select}"]
    if "busy" in tier.fall_through:
        notes.append(f"spills when busy after {_seconds(tier.busy_wait)}")
    return ", ".join(notes)


def _upstream(u: Upstream) -> str:
    bits = [f"{u.type}", u.base_url or "", f"max_concurrent={u.max_concurrent}"]
    if u.context:
        bits.append(f"context={u.context}")
    if u.paused:
        bits.append("PAUSED")
    return "  ".join(b for b in bits if b)


def describe(cfg: Config) -> str:
    out: list[str] = []
    out.append("listeners")
    out.append(f"  service  {cfg.server.host}:{cfg.server.port}")
    if not cfg.admin.enabled:
        out.append("  admin    disabled")
    elif cfg.admin.socket:
        out.append(f"  admin    unix:{cfg.admin.socket}")
    else:
        out.append(f"  admin    {cfg.admin.host}:{cfg.admin.port}")

    out.append(f"\nupstreams ({len(cfg.upstreams)})")
    for u in cfg.upstreams:
        out.append(f"  {u.name}  {_upstream(u)}")

    out.append(f"\nmodel groups ({len(cfg.models)})")
    for group in cfg.models:
        router = cfg.routers[group.router]
        kind = f"  kind={','.join(group.kind)}" if group.kind else ""
        out.append(f"  {group.name}  (router {group.router}){kind}")
        by_upstream = {m.upstream: m for m in group.members}
        placed: set[str] = set()
        for i, tier in enumerate(router.tiers, 1):
            members = [by_upstream[u] for u in tier.upstreams if u in by_upstream]
            placed.update(m.upstream for m in members)
            listing = "; ".join(_member(m) for m in members) or "(no members of this group)"
            out.append(f"    tier {i} [{_tier(tier)}]: {listing}")
        for member in group.members:
            if member.upstream not in placed:
                out.append(f"    unreachable: {_member(member)}")

    out.append(f"\nkeys ({len(cfg.keys)})")
    if not cfg.keys:
        out.append("  none (every request is refused: add a key)")
    for key in cfg.keys:
        flags = []
        if not key.enabled:
            flags.append("disabled")
        if key.capture_bodies:
            flags.append("capture_bodies")
        allowed = ",".join(key.models) if key.models is not None else "all models"
        suffix = f"  [{', '.join(flags)}]" if flags else ""
        if key.is_open:
            flags.insert(0, "open: no key needed")
            suffix = f"  [{', '.join(flags)}]"
        out.append(f"  {key.name}  priority={key.priority}  {allowed}{suffix}")

    stats = cfg.stats
    if stats.enabled:
        tiers = ", ".join(
            f"{_seconds(tier.bucket)} buckets kept {_seconds(tier.retention)}"
            for tier in stats.tiers
        )
        out.append(f"\nstats: {tiers}; flushed every {_seconds(stats.flush_interval)}")
    else:
        out.append("\nstats: disabled")
    return "\n".join(out)
