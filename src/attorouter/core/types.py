from __future__ import annotations

from typing import NamedTuple

from ..config.schema import Member, Upstream


class Target(NamedTuple):
    """One place a request can go: an upstream and the member that names the model on it."""

    upstream: Upstream
    member: Member
