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
- **Restore:** `uv run trading-agent restore --file /path/to/backup_dir` (validates a staged backup, then transactionally restores the DB using the existing matching audit key; a different key is rejected)
- **Rollback active deployment:** `uv run trading-agent rollback` or `POST /v1/rollback` (admin role required)
- **Audit verification:** `uv run trading-agent audit` or `GET /v1/audit/verify`

## Retraining incomplete predictor records

Do not promote a legacy record that lacks fitted trees, biases or preprocessing. Retrain from authorized source data using a fresh evaluation partition; saved training settings alone cannot reconstruct missing model state. The [reference bundle](../examples/retrained-reference-2026-12-05/README.md) demonstrates complete data-only exports, fresh-process reload verification and unchanged selection/holdout gates on synthetic data. Its script requires new output/state directories and disables activation. Use existing installed environments, bound numerical worker threads, and remove temporary verification environments when finished.
