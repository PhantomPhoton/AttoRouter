from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "config.example"

MINIMAL = """
upstreams:
  - { name: a, type: openai, base_url: "http://a.lan/v1", max_concurrent: 1 }
  - { name: b, type: ollama, base_url: "http://b.lan:11434", max_concurrent: 2, context: 8192 }
routers:
  r:
    tiers:
      - upstreams: [a]
      - upstreams: [b]
models:
  - name: m
    router: r
    members: [a, b]
"""


@pytest.fixture
def minimal_yaml() -> str:
    return MINIMAL


@pytest.fixture
def example_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("KITCHEN_KEY", "kitchen-secret-123456")
    monkeypatch.setenv("BATCH_KEY", "batch-secret-1234567")
