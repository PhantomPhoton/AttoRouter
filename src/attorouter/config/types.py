"""Small reusable field types for the config schema."""

from __future__ import annotations

import re
from typing import Annotated, Any

from pydantic import AfterValidator, BeforeValidator, StringConstraints

_DURATION = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(ms|s|m|h|d|w|y)\s*$")
_UNITS = {
    "ms": 0.001,
    "s": 1.0,
    "m": 60.0,
    "h": 3600.0,
    "d": 86400.0,
    "w": 604800.0,
    "y": 31536000.0,
}
_PERCENT = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*%\s*$")


def parse_duration(value: Any) -> float:
    """Parse ``500ms`` / ``10s`` / ``5m`` / ``1h`` / ``30d`` / ``2w`` / ``1y`` into seconds.

    A year is 365 days; ``m`` is minutes.
    """
    if isinstance(value, bool):
        raise ValueError("expected a duration like '10s'")
    if isinstance(value, int | float):
        if value == 0:
            return 0.0
        raise ValueError("durations need a unit, e.g. '10s', '5m', '1h'")
    if not isinstance(value, str):
        raise ValueError("expected a duration like '10s'")
    match = _DURATION.match(value)
    if not match:
        raise ValueError(f"invalid duration {value!r}; use 500ms, 10s, 5m, 1h, 30d, 2w or 1y")
    return float(match.group(1)) * _UNITS[match.group(2)]


def parse_percent(value: Any) -> float:
    """Parse ``10%`` into the fraction 0.10."""
    if isinstance(value, bool):
        raise ValueError("expected a percentage like '10%'")
    if isinstance(value, int | float):
        raise ValueError("percentages need a '%' sign, e.g. '10%'")
    if not isinstance(value, str):
        raise ValueError("expected a percentage like '10%'")
    match = _PERCENT.match(value)
    if not match:
        raise ValueError(f"invalid percentage {value!r}; use e.g. '10%'")
    return float(match.group(1)) / 100.0


Duration = Annotated[float, BeforeValidator(parse_duration)]
"""A duration, stored as seconds."""

Percent = Annotated[float, BeforeValidator(parse_percent)]
"""A percentage written as ``10%``, stored as a fraction."""

# Upstream and router names are used in ``upstream/model`` shorthand, so no slashes.
Identifier = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")]


def _no_whitespace(value: str) -> str:
    if not value or any(ch.isspace() for ch in value):
        raise ValueError("must be non-empty and contain no whitespace")
    return value


ModelName = Annotated[str, AfterValidator(_no_whitespace)]
"""A public model-group name or an upstream model name (may contain ``:``, ``/``, ``.``)."""
