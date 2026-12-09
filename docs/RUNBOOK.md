# Operational Runbook — Self-Improving AI Trading Agent (v0.3)

> **Data Boundary:** No live market-data vendor APIs or live brokerage connections are configured or required. Use local read-only historical files (`CSVBarAdapter`, `JSONBarAdapter`, `SQLiteBarAdapter`) or synthetic regimes.

## Installation & Quickstart

```sh
uv sync --locked --python 3.12
uv run trading-agent init --write-tokens .local/trading_agent/tokens.json
uv run trading-agent generate-data --out .local/bars.json --regime predictable_momentum
uv run trading-agent serve --port 8081
# Open http://127.0.0.1:8081/ and paste the admin or researcher token from .local/trading_agent/tokens.json
```

## CLI & API Operations

- **Run loop & inspect experiments:** `uv run trading-agent run-loop --file req.json`, `uv run trading-agent experiments` (`GET /v1/experiments`, `GET /v1/hypotheses`)
- **CPCV/PBO, Walk-Forward & Portfolio:** `uv run trading-agent cpcv --file req.json` (`POST /v1/cv/cpcv`), `uv run trading-agent walk-forward --file req.json` (`POST /v1/cv/walk-forward`), `uv run trading-agent portfolio-eval --file portfolio.json` (`POST /v1/portfolio/evaluate`)
- **Local historical PIT ingestion:** `uv run trading-agent ingest --adapter csv --file data.csv --symbol SYM` (`POST /v1/adapters/load`, sandboxed to `allowed_data_dir`)
- **Inference without retraining:** `uv run trading-agent predict --model-id <id> --version <n> --file rows.json` (`POST /v1/predict`)
- **Paper trading sessions:** `uv run trading-agent paper-start --session-id <sid> --model-id <id> --version <n>`, `uv run trading-agent paper-step --session-id <sid> --file bars.json` (`/v1/paper/sessions`)
- **Telemetry & audit:** `uv run trading-agent telemetry` (`GET /v1/telemetry`), `uv run trading-agent audit` (`GET /v1/audit/verify`)

## Backup, Restore & Rollback

- **Backup:** `uv run trading-agent backup --out /path/to/backup_dir`
- **Restore:** `uv run trading-agent restore --file /path/to/backup_dir` (validates staged v2 snapshot + matching audit key before transactional SQLite publication and WAL re-enable)
- **Rollback active deployment:** `uv run trading-agent rollback` or `POST /v1/rollback` (admin role required; paper-session risk breaches never change deployments)
- **Schema upgrade:** Existing `v1` databases automatically migrate to `PRAGMA user_version = 2` (WAL mode) on open without altering existing models, deployments, or audit events.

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

## Paper-session halt and valuation semantics

`auto_rollback_drawdown` remains an accepted request field for compatibility, but now halts only the paper session (`status=halted`, `rollback_triggered=false`, `rollback_result=null`). Global deployment rollback requires the separate administrator operation. The historical halt reason `auto_rollback_drawdown_breached` is retained.

On an outage, the first received bar marks held exposure at its supplied close and persists the resulting PnL, valuation timestamp and risk event without placing a new trade. Open exposure remains in state; neither outage nor drawdown halts imply a filled liquidation. A halted session stops processing subsequent bars, so its valuation remains as of `last_bar_ts` until operator reconciliation. Replaying the marked bar cannot charge the loss twice. Existing historical states are preserved; this fix cannot reconstruct inventory or PnL erased by older software. Reconcile affected sessions from original data before reuse.

## Evaluation accounting

Strategy volume participation uses a causal trailing 64-bar positive-volume median, including the current decision bar. L2 execution applies actual partial-fill quantities before costs and returns; unfilled orders are not held exposure. Portfolio rebalancing starts from weights drifted by prior asset returns and fees. `final_weights` describes the resulting post-return holdings, rather than the last optimizer target.

Ensemble CV/CPCV refits each constituent (including nested ensembles and its preprocessing) on each purged training fold. Composition, weights and gain are the fixed candidate recipe being evaluated; these scores do not constitute nested validation of the entire adaptive search. Candidate and cumulative-trial promotion checks require all four stress scenarios to pass and their worst drawdown to remain within `max_stress_drawdown`.

## Fintech API input and privacy limits

As of 2026-12-06, numeric bar/prediction/risk/configuration inputs must be finite. Requests above 2,000,000 bytes reject with 413, including chunked/streamed bodies. Split large research datasets into supported smaller requests or use the documented local file workflow; do not bypass the API budget. Invalid bodies produce controlled redacted 422 responses. Financial /v1/ responses are private/no-store, including authorization denials; exported files and browser storage still require their own privacy controls. See [current evidence and remaining full-project gates](verification/2026-12-06-fintech-boundaries/REPORT.md).

## Standalone-first verification and free operating scope

Follow [current source/evidence](verification/2026-12-09-standalone/REPORT.md). Keep the local deterministic path usable without paid models, data subscriptions or hosted services. Configure only explicitly entitled free source adapters, retain raw capture/coverage/rights evidence and block unknown source permissions. Full standalone acceptance remains open; complete all 15 projects 81–95 before ArthaVenture.
