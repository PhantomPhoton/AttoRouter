"""AttoRouter: a small, self-hosted LLM gateway."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("attorouter")
except PackageNotFoundError:
    __version__ = "unknown"
