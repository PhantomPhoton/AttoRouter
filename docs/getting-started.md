# Quick start

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                    # install
uv sync --extra tokenizers                 # optional: exact token counting from local tokenizer.json files
cp -r config.example config                # then edit upstreams.yaml, models.yaml and keys.yaml
uv run attorouter check -c config          # validate and print the resolved routing
uv run attorouter serve -c config          # run
```

Point a client at the service listener (`http://localhost:4000`) with one of your access keys:

```bash
curl http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer $KITCHEN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "llama-70b", "messages": [{"role": "user", "content": "Hello"}], "stream": true}'
```

The admin UI is on a separate listener, `http://127.0.0.1:4001`: live monitor, usage graphs, routing dry-run and key management.

### Container

The `Dockerfile` builds a small image (Python 3.13, non-root user, `tokenizers` extra included):

```bash
docker build -t attorouter .
docker run --rm -p 4000:4000 \
  -v ./config:/config \
  -v attorouter-data:/data \
  -e KITCHEN_KEY=... \
  attorouter
```

- The config directory is read from `/config` (`ATTOROUTER_CONFIG`). Mount it read-write if you want the UI to edit files in it (see [Config editing](./admin.md#config-editing)).
- Inside a container the listeners must bind to all interfaces: set `server.host: 0.0.0.0` and `server.state_dir: /data` (the volume) in the config.
- The admin listener is loopback-only by default, so it is unreachable from outside the container. To use the UI, set `admin.host: 0.0.0.0` and `admin.allow_remote: true`, and publish port `4001` only to a network you trust, or better, behind an authenticating reverse proxy (see [Admin listener and UI](./admin.md)).
- The health check calls `GET /healthz` on port `4000`.

---
