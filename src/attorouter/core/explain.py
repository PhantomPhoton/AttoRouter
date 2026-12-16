"""A read-only "what would happen?" walk of a router for one request (the admin dry-run).

Mirrors ``Scheduler._place`` without granting anything or touching state.
"""

from __future__ import annotations

from typing import Any

from ..config.schema import ModelGroup
from .context import Assessment
from .runtime import Runtime


def explain_route(
    runtime: Runtime,
    group: ModelGroup,
    assessment: Assessment,
    *,
    owner: str | None = None,
    owner_limit: int | None = None,
) -> dict[str, Any]:
    scheduler = runtime.scheduler
    router = runtime.config.routers[group.router]
    tiers: list[dict[str, Any]] = []
    outcome: str | None = None

    key_busy = (
        owner is not None
        and owner_limit is not None
        and scheduler.owner_in_flight.get(owner, 0) >= owner_limit
    )
    if key_busy:
        outcome = f"queued: key {owner!r} is at its concurrency limit ({owner_limit})"

    targets_by_tier = scheduler._tiers[group.name]  # noqa: SLF001 (same package, read-only)
    for index, (tier, targets) in enumerate(zip(router.tiers, targets_by_tier, strict=True)):
        members = []
        eligible, free = [], []
        for target in targets:
            name = target.upstream.name
            state = runtime.state_of(name)
            window = scheduler.input_of(target, assessment.output)
            fits = assessment.fits(name, window)
            in_flight = scheduler.in_flight[name]
            has_slot = in_flight < target.upstream.max_concurrent
            if state != "healthy":
                verdict = f"not used: {state}"
            elif name in assessment.lacking:
                missing = ", ".join(sorted(assessment.lacking[name]))
                verdict = f"not used: it does not support {missing}"
            elif not fits:
                context, need = assessment.too_small.get(name, (window, "?"))
                verdict = f"not used: input {context} is smaller than the ~{need} tokens needed"
            elif not has_slot:
                verdict = "eligible, but every slot is busy"
            else:
                verdict = "eligible, slot free"
            if state == "healthy" and fits:
                eligible.append(name)
                if has_slot:
                    free.append(name)
            members.append(
                {
                    "upstream": name,
                    "model": target.member.model,
                    "state": state,
                    "in_flight": in_flight,
                    "max_concurrent": target.upstream.max_concurrent,
                    "fits": fits,
                    "capabilities": sorted(scheduler.caps_of(target).yes),
                    "loaded": (
                        runtime.loaded_models.is_loaded(name, target.member.model)
                        if target.upstream.type == "ollama" and runtime.loaded_models.known(name)
                        else None
                    ),
                    "verdict": verdict,
                }
            )
        sure = assessment.confirmed  # empty unless the request needs a capability
        loaded_names = [m["upstream"] for m in members if m["loaded"] and m["upstream"] in free]
        step: dict[str, Any] = {
            "tier": index + 1,
            "select": tier.select,
            "fall_through": list(tier.fall_through),
            "members": members,
        }
        if outcome is None:
            if free:
                picks = free
                note = ""
                if 0 < len([n for n in free if n in sure]) < len(free):
                    picks = [n for n in free if n in sure]
                    note = ", preferring members known to support what it needs"
                    loaded_names = [n for n in loaded_names if n in picks]
                if tier.select != "first" and 0 < len(loaded_names) < len(picks):
                    picks, note = loaded_names, f"{note}, preferring the one with the model loaded"
                step["result"] = f"picks one of {', '.join(picks)} ({tier.select}{note})"
                outcome = f"served by tier {index + 1}: {', '.join(picks)} ({tier.select}{note})"
            elif eligible:
                if "busy" in tier.fall_through:
                    step["result"] = (
                        f"all busy: waits up to {tier.busy_wait:g}s, then falls to the next tier"
                    )
                else:
                    step["result"] = "all busy: waits here for a free slot"
                    outcome = f"queued at tier {index + 1} until one of {', '.join(eligible)} frees"
            else:
                step["result"] = "no eligible member: skipped"
        tiers.append(step)
    if outcome is None:
        if router.queue.max_wait > 0:
            bound = f"503 after {router.queue.max_wait:g}s"
        else:
            bound = "waits until the client leaves or a member frees"
        outcome = f"queued: no member can take this request right now ({bound})"
    return {
        "model": group.name,
        "router": group.router,
        "needs_tokens": assessment.needs,
        "reserved_output": assessment.output,
        "required_capabilities": sorted(assessment.required),
        "tiers": tiers,
        "outcome": outcome,
    }
