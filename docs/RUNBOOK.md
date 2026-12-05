# Operational Runbook — Self-Improving AI Trading Agent (v0.3)

## Installation & Quickstart

```sh
uv sync --locked --python 3.12
uv run trading-agent init
uv run trading-agent generate-data --out .local/bars.json --regime predictable_momentum
uv run trading-agent serve --port 8081
# Open http://127.0.0.1:8081/ for the zero-CDN Web Console
```

## CLI & API Operations

- **Run loop & inspect experiments:** `uv run trading-agent run-loop --file req.json`, `uv run trading-agent experiments` (`GET /v1/experiments`, `GET /v1/hypotheses`)
- **Inference without retraining:** `uv run trading-agent predict --model-id <id> --version <n> --file rows.json` (`POST /v1/predict`)
- **Paper trading sessions:** `uv run trading-agent paper-start --session-id <sid> --model-id <id> --version <n>`, `uv run trading-agent paper-step --session-id <sid> --file bars.json` (`/v1/paper/sessions`)
- **Telemetry & audit:** `uv run trading-agent telemetry` (`GET /v1/telemetry`), `uv run trading-agent audit` (`GET /v1/audit/verify`)

## Backup, Restore & Rollback

- **Backup:** `uv run trading-agent backup --out /path/to/backup_dir`
- **Restore:** `uv run trading-agent restore --file /path/to/backup_dir` (validates staged v2 snapshot + matching audit key before transactional SQLite publication)
- **Rollback active deployment:** `uv run trading-agent rollback` or `POST /v1/rollback` (admin role required; also triggered automatically by `PaperTradingManager` when `auto_rollback_drawdown` is breached)
- **Schema upgrade:** Existing `v1` databases automatically migrate to `PRAGMA user_version = 2` on open without altering existing models, deployments, or audit events.

## Verification Suite

```sh
uv run ruff check .
uv run ruff format --check .
uv run pytest -q --cov=self_improving_trading_agent --cov-fail-under=90
uv run python scripts/smoke.py
uv run python scripts/benchmark.py
uv run python scripts/acceptance_drills.py
uv run pip-audit --skip-editable --format json >/dev/null
uv build
```
