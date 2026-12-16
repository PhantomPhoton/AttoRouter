# Security

- Bind address defaults to `127.0.0.1`; exposing it is an explicit choice (`server.host`).
- The admin UI and API live on a **separate listener**, loopback-only by default, with Host/Origin checks. It has no authentication of its own: authenticate it with a reverse proxy, or turn it off with `admin.enabled: false`. See [Admin listener and UI](./admin.md).
- Client keys only work on the service listener, and nothing administrative is reachable there.
- Secrets resolve from env/files at load time; never logged, never returned by the API.
- Keys may be stored hashed; comparison is constant-time.
- Upstream API keys are only sent to their own upstream. Client `Authorization` headers are stripped before forwarding.
- Prompts and responses are never recorded unless the specific access key has `capture_bodies: true`; the text is streamed live over the admin WebSocket only, and is never stored (not on disk, not in a server-side buffer) or logged.
- No telemetry, no phone-home.
- TLS is expected to be terminated by a reverse proxy (Caddy/Traefik/nginx), for both listeners. The WebSocket works behind them.

---
