"""Access-key hashing and comparison."""

from __future__ import annotations

import hashlib
import hmac

HASH_PREFIX = "sha256:"


def hash_key(plaintext: str) -> str:
    """Return ``sha256:<hex>`` for a plaintext key, suitable for storing in keys.yaml."""
    return HASH_PREFIX + hashlib.sha256(plaintext.encode()).hexdigest()


def verify_key(presented: str, stored: str) -> bool:
    """Constant-time check of a presented key against a stored plaintext or ``sha256:`` value."""
    candidate = hash_key(presented) if stored.startswith(HASH_PREFIX) else presented
    return hmac.compare_digest(candidate.encode(), stored.encode())
