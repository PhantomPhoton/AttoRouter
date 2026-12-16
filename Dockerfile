FROM python:3.13-slim-bookworm AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /src

ENV UV_COMPILE_BYTECODE=1
ENV UV_PYTHON_DOWNLOADS=never
ENV UV_LINK_MODE=copy
ENV UV_PROJECT_ENVIRONMENT=/app

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src

RUN uv sync --frozen --no-dev --no-editable --extra tokenizers

FROM python:3.13-slim-bookworm

WORKDIR /app

ENV PATH="/app/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    ATTOROUTER_CONFIG=/config

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl iputils-ping \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 attorouter \
    && useradd --system --uid 10001 --gid attorouter --create-home attorouter \
    && mkdir -p /config /data \
    && chown attorouter:attorouter /config /data

COPY --from=builder --chown=attorouter:attorouter /app /app

USER attorouter

# 4000 is the client API; 4001 is the admin listener (loopback-only unless the config says
# otherwise, see admin.allow_remote in the README).
EXPOSE 4000 4001

# Mount the config directory at /config and set server.state_dir to /data to keep statistics.
VOLUME ["/data"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:4000/healthz')" || exit 1

CMD ["attorouter", "serve"]
