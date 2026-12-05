# Operational Runbook — Self-Improving AI Trading Agent

## Installation & Quickstart

```sh
uv sync --locked --python 3.12
uv run trading-agent init
uv run trading-agent generate-data --out .local/bars.json --regime predictable_momentum
uv run trading-agent serve --port 8081
```

## Backup, Restore & Rollback

- **Backup:** `uv run trading-agent backup --out /path/to/backup_dir`
- **Restore:** `uv run trading-agent restore --file /path/to/backup_dir` (restores SQLite DB + HMAC key and verifies audit chain)
- **Rollback active deployment:** `uv run trading-agent rollback` or `POST /v1/rollback` (admin role required)
- **Audit verification:** `uv run trading-agent audit` or `GET /v1/audit/verify`
