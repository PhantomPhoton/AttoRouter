import asyncio
import signal
import socket

import httpx

from attorouter.config import parse_config
from attorouter.runner import build_servers, describe_listeners, serve


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def config(minimal_yaml: str, admin: str) -> str:
    return minimal_yaml + f"\nserver: {{ host: 127.0.0.1, port: {free_port()} }}\n" + admin


def test_admin_disabled_means_a_single_listener(minimal_yaml):
    loaded = parse_config(config(minimal_yaml, "admin: { enabled: false }\n"))
    assert len(build_servers(loaded)) == 1
    assert "admin listener: disabled" in describe_listeners(loaded)


def test_admin_enabled_builds_two_listeners(minimal_yaml):
    loaded = parse_config(config(minimal_yaml, f"admin: {{ port: {free_port()} }}\n"))
    assert len(build_servers(loaded)) == 2


async def test_serve_continues_when_signal_handlers_are_not_supported(minimal_yaml, monkeypatch):
    loaded = parse_config(config(minimal_yaml, "admin: { enabled: false }\n"))

    class WindowsServer:
        should_exit = False

        async def serve(self):
            return None

    server = WindowsServer()
    monkeypatch.setattr("attorouter.runner.build_servers", lambda _loaded: [server])

    registrations = []

    def unsupported(_sig, _callback):
        registrations.append(_sig)
        raise NotImplementedError

    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "add_signal_handler", unsupported)

    await serve(loaded)

    assert registrations == [signal.SIGINT, signal.SIGTERM]
    assert server.should_exit


async def test_two_real_listeners_are_separate(minimal_yaml):
    admin_port = free_port()
    loaded = parse_config(config(minimal_yaml, f"admin: {{ port: {admin_port} }}\n"))
    servers = build_servers(loaded)
    tasks = [asyncio.create_task(s.serve()) for s in servers]
    try:
        service_port = loaded.config.server.port
        async with httpx.AsyncClient() as client:
            for _ in range(100):
                if all(s.started for s in servers):
                    break
                await asyncio.sleep(0.05)
            service = f"http://127.0.0.1:{service_port}"
            admin = f"http://127.0.0.1:{admin_port}"
            assert (await client.get(f"{service}/healthz")).status_code == 200
            assert (await client.get(f"{admin}/healthz")).status_code == 200
            assert (await client.get(f"{admin}/admin/state")).status_code == 200
            assert (await client.get(f"{service}/admin/state")).status_code == 404
    finally:
        for s in servers:
            s.should_exit = True
        await asyncio.gather(*tasks)


async def test_end_to_end_probes_and_pausing_through_the_admin_api(tmp_path):
    from attorouter.config import load_config

    from .support import fake_upstream, write_config

    async with fake_upstream() as upstream:
        service_port, admin_port = free_port(), free_port()
        directory = tmp_path / "config"
        write_config(
            directory,
            f"""
server: {{ host: 127.0.0.1, port: {service_port} }}
admin: {{ port: {admin_port}, allow_config_edit: true }}
upstreams:
  - name: gpu   # the fast one
    type: ollama
    base_url: "{upstream.url}"
    max_concurrent: 1
    health: {{ interval: 100ms, recovery_threshold: 1 }}
  - name: cloud
    type: openai
    base_url: "{upstream.url}/v1"
    max_concurrent: 4
    health: {{ probe: none }}
routers:
  r:
    queue: {{ max_wait: 300ms }}
    tiers: [ {{ upstreams: [gpu] }}, {{ upstreams: [cloud] }} ]
models:
  - {{ name: m, router: r, members: [ {{ upstream: gpu, model: g }}, {{ upstream: cloud, model: c }} ] }}
keys:
  - {{ name: anonymous, key: "" }}
""",
        )
        path = directory / "upstreams.yaml"
        loaded = load_config(directory)
        servers = build_servers(loaded)
        tasks = [asyncio.create_task(s.serve()) for s in servers]
        try:
            service, admin = f"http://127.0.0.1:{service_port}", f"http://127.0.0.1:{admin_port}"
            body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
            async with httpx.AsyncClient(timeout=5) as client:
                for _ in range(100):
                    if all(s.started for s in servers):
                        break
                    await asyncio.sleep(0.05)

                async def served_by() -> str:
                    r = await client.post(f"{service}/v1/chat/completions", json=body)
                    return r.headers["x-attorouter-upstream"]

                async def state_of(name: str) -> str:
                    listing = (await client.get(f"{admin}/admin/upstreams")).json()
                    return next(u["state"] for u in listing if u["name"] == name)

                for _ in range(100):  # wait for the first probe to pass
                    if await state_of("gpu") == "healthy":
                        break
                    await asyncio.sleep(0.05)
                assert await served_by() == "gpu"

                r = await client.post(f"{admin}/admin/upstreams/gpu/pause")
                assert r.json()["state"] == "paused"
                assert await served_by() == "cloud"
                assert "paused: true" in path.read_text() and "# the fast one" in path.read_text()

                await client.post(f"{admin}/admin/upstreams/gpu/resume")
                for _ in range(100):  # it has to pass a probe again first
                    if await state_of("gpu") == "healthy":
                        break
                    await asyncio.sleep(0.05)
                assert await state_of("gpu") == "healthy"
                assert await served_by() == "gpu"
        finally:
            for s in servers:
                s.should_exit = True
            await asyncio.gather(*tasks)
