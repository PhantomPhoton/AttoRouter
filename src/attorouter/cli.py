"""Command-line entry point: ``attorouter serve | check | hash-key``."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import getpass
import logging
import os
import sys
from collections.abc import Sequence

from . import __version__
from .config import ConfigError, LoadedConfig, load_config, runtime_problems
from .config.describe import describe
from .security import hash_key

DEFAULT_CONFIG = "config"


def _add_config_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-c",
        "--config",
        default=os.environ.get("ATTOROUTER_CONFIG", DEFAULT_CONFIG),
        help=f"config directory (default: $ATTOROUTER_CONFIG or ./{DEFAULT_CONFIG})",
    )


def _load(path: str) -> LoadedConfig | None:
    """Load and fully check a config, printing every problem. None means it is unusable."""
    try:
        loaded = load_config(path)
    except ConfigError as exc:
        _print_problems(path, exc.problems)
        return None
    problems = runtime_problems(loaded.config, loaded.resolve_path)
    if problems:
        _print_problems(path, problems)
        return None
    return loaded


def _print_problems(path: str, problems: list[str]) -> None:
    print(f"{path}: {len(problems)} problem{'s' if len(problems) != 1 else ''}", file=sys.stderr)
    for problem in problems:
        print(f"  - {problem}", file=sys.stderr)


def cmd_check(args: argparse.Namespace) -> int:
    loaded = _load(args.config)
    if loaded is None:
        return 1
    print(f"{args.config}: OK\n")
    print(describe(loaded.config))
    if loaded.warnings:
        print(f"\nwarnings ({len(loaded.warnings)})")
        for warning in loaded.warnings:
            print(f"  - {warning}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    loaded = _load(args.config)
    if loaded is None:
        return 1
    log = logging.getLogger("attorouter")
    for warning in loaded.warnings:
        log.warning(warning)

    from .runner import serve

    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(serve(loaded))
    return 0


def cmd_hash_key(args: argparse.Namespace) -> int:
    if sys.stdin.isatty():
        secret = getpass.getpass("Key to hash: ")
    else:
        secret = sys.stdin.read().rstrip("\r\n")
    if not secret:
        print("no key given", file=sys.stderr)
        return 1
    print(hash_key(secret))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="attorouter", description="A small, self-hosted LLM gateway."
    )
    parser.add_argument("--version", action="version", version=f"attorouter {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the gateway")
    _add_config_arg(serve)
    serve.set_defaults(func=cmd_serve)

    check = sub.add_parser(
        "check", help="validate the config directory and print the resolved routing"
    )
    _add_config_arg(check)
    check.set_defaults(func=cmd_check)

    hash_cmd = sub.add_parser("hash-key", help="read a key on stdin and print its sha256: form")
    hash_cmd.set_defaults(func=cmd_hash_key)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    code: int = args.func(args)
    if argv is None:
        sys.exit(code)
    return code
