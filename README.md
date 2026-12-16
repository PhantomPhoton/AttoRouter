<p align="center"><img src="assets/logo.png" alt="AttoRouter logo" width="128" height="128"></p>

<h1 align="center">AttoRouter</h1>

A small, self-hosted LLM gateway. Think "LiteLLM, but for a home lab".

AttoRouter sits in front of one or more LLM servers (Ollama, llama.cpp, vLLM, LM Studio, OpenAI, Anthropic, OpenRouter, anything OpenAI-compatible) and gives your clients **one endpoint, one set of keys, and a scheduler that understands that your GPU can only do one thing at a time.**

- **Capacity-aware.** Each upstream declares `max_concurrent`. AttoRouter never sends more than that and queues the rest in priority order.
- **Simple routing that composes.** Tiers, selection policies and fall-through rules cover failover, spill-over, load balancing and random distribution.
- **Plain files for config.** One YAML file per section (`upstreams.yaml`, `models.yaml`, `keys.yaml`, ...), so Ansible or Nix can own some and the UI others.
- **Multi-protocol.** Clients can speak OpenAI, Anthropic or Ollama; upstreams can be any of the three. AttoRouter translates between them.
- **Watchable.** A live view of every request: queued, routed where, streaming, done or failed.
- **Operable.** Pause an upstream for maintenance (or gaming), let in-flight work drain, resume later. Config hot-reloads without dropping requests.
- **Tiny footprint.** One process, no Redis, no Postgres, no external services, no Node toolchain.

## Quick start

### Docker

Run the prebuilt image from GitHub Container Registry:

```bash
docker run --rm -p 4000:4000 \
  -v ./config:/config:ro \
  -v attorouter-data:/data \
  -e KITCHEN_KEY=... \
  -e BATCH_KEY=... \
  -e OPENAI_API_KEY=... \
  ghcr.io/phantomphoton/attorouter:latest
```

The container reads configuration from `/config` and persists usage and response-pin data under `/data`. It listens on port `4000`; the admin UI remains on `127.0.0.1:4001` inside the container unless [configured otherwise](docs/admin.md).

### From source

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                    # install
uv sync --extra tokenizers                 # optional: exact local tokenizer.json counting
cp -r config.example config                # then edit upstreams.yaml, models.yaml and keys.yaml
uv run attorouter check -c config          # validate and print the resolved routing
uv run attorouter serve -c config          # run
```

Point a client at `http://localhost:4000` with one of your access keys:

```bash
curl http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer $KITCHEN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "llama-70b", "messages": [{"role": "user", "content": "Hello"}], "stream": true}'
```

The admin UI is on `http://127.0.0.1:4001`. See [Getting started](docs/getting-started.md) for container, configuration, and full startup details.

## Screenshots

The admin UI adapts to light and dark system preferences.

<table>
  <tr>
    <td align="center">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/monitor-dark.png">
        <img src="assets/screenshots/monitor-light.png" alt="Live request monitor" width="480">
      </picture>
      <br><strong>Live monitor</strong>
    </td>
    <td align="center">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/usage-dark.png">
        <img src="assets/screenshots/usage-light.png" alt="Usage statistics" width="480">
      </picture>
      <br><strong>Usage statistics</strong>
    </td>
  </tr>
  <tr>
    <td align="center">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/dryrun-dark.png">
        <img src="assets/screenshots/dryrun-light.png" alt="Routing dry run" width="480">
      </picture>
      <br><strong>Routing dry run</strong>
    </td>
    <td align="center">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/keys-dark.png">
        <img src="assets/screenshots/keys-light.png" alt="Key management" width="480">
      </picture>
      <br><strong>Key management</strong>
    </td>
  </tr>
</table>

## Documentation

### Using

- [Getting started](docs/getting-started.md)
- [Concepts](docs/concepts.md)
- [Configuration](docs/configuration.md)
- [Client API](docs/client-api.md)
- [Access keys and priority](docs/access-keys.md)

### Routing

- [Upstreams](docs/upstreams.md)
- [Model groups](docs/model-groups.md)
- [Routing](docs/routing.md)
- [Context windows](docs/context-windows.md)
- [Model capabilities](docs/capabilities.md)
- [Loaded-model awareness](docs/model-loaded-awareness.md)
- [llama.cpp slot pinning](docs/llamacpp-slot-pinning.md)
- [Scheduling and queueing](docs/scheduling.md)
- [Session affinity](docs/session-affinity.md)
- [Prompt caching](docs/prompt-caching.md)

### Operating

- [Health, pausing and draining](docs/health.md)
- [Live request monitor](docs/live-monitor.md)
- [Usage statistics](docs/usage.md)
- [Admin listener and UI](docs/admin.md)
- [Command line](docs/command-line.md)

### Architecture

- [Architecture](docs/architecture.md)
- [Persistence](docs/persistence.md)
- [Security](docs/security.md)
- [Scope](docs/scope.md)
- [Development](docs/development.md)
- [How it differs from LiteLLM](docs/comparison.md)
