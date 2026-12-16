# Development

```bash
uv sync                                       # install deps
uv run attorouter check -c config             # validate
uv run attorouter serve -c config             # run
uv run pytest                                 # tests
uv run ruff check . && uv run ruff format .   # lint / format
```

---
