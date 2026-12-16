"""Offline token counting. Tokenizers are only ever loaded from local files."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

log = logging.getLogger("attorouter.tokens")

CHARS_PER_TOKEN = 3.0  # deliberately pessimistic: English is ~4, code and CJK are worse


class Tokenizer(Protocol):
    #: True when counting is slow enough that it should run in a worker thread.
    blocking: bool

    def count(self, text: str) -> int: ...


class EstimateTokenizer:
    blocking = False

    def count(self, text: str) -> int:
        return math.ceil(len(text) / CHARS_PER_TOKEN)


class HFTokenizer:
    """A Hugging Face ``tokenizer.json`` loaded from disk (``attorouter[tokenizers]``)."""

    blocking = True

    def __init__(self, path: Path) -> None:
        from tokenizers import Tokenizer as _HF  # optional dependency, imported lazily

        self._tokenizer: Any = _HF.from_file(str(path))

    def count(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)


class Tokenizers:
    """Loads each distinct tokenizer spec once. A spec that fails to load degrades to
    ``estimate`` (with one warning) rather than breaking requests."""

    def __init__(self, resolve_path: Callable[[Path | str], Path]) -> None:
        self._resolve_path = resolve_path
        self._loaded: dict[str, Tokenizer] = {"estimate": EstimateTokenizer()}

    def get(self, spec: str) -> Tokenizer:
        found = self._loaded.get(spec)
        if found is not None:
            return found
        try:
            if not spec.startswith("hf:"):
                raise ValueError("unknown tokenizer spec")
            tokenizer: Tokenizer = HFTokenizer(self._resolve_path(spec[3:]))
        except Exception as exc:
            log.warning(
                "could not load tokenizer %r (%s); using the conservative estimate instead",
                spec,
                type(exc).__name__,
            )
            tokenizer = self._loaded["estimate"]
        self._loaded[spec] = tokenizer
        return tokenizer
