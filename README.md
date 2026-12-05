# Self-Improving AI Trading Agent

Component/project **81** of the Global Financial Intelligence & Quantitative Trading Platform — a full standalone trading research, self-improvement, validation, paper-trading, and governance console product.

> **Note:** All validations run strictly on synthetic/operator-supplied datasets in paper/simulation mode; no live trading or production service deployment is enabled.

## Capabilities

- **Iterative Closed Self-Improvement Loop:** Discovers, evaluates, and refines candidate policies (`Ridge`, `ElasticNet`, `HistGradientBoostingRegressor`, `PyTorch MLP`, and `WeightedEnsemble`) across multi-round hypothesis generation (`max_rounds=1..5`) strictly on causal trailing `v1` (6-feature) or `v2` (14-feature) point-in-time inputs and chronological `train / validation / untouched_holdout` splits.
- **Anti-Overfitting & Independent Risk Controls:** Enforces single-use SHA-256 untouched holdout locks, Purged & Embargoed K-Fold CV (`cv.py`), block-bootstrap Sharpe confidence intervals, cumulative-trial Bailey & López de Prado Deflated Sharpe Ratio (DSR), 4-scenario stress battery (`cost_vol_stress`, `latency_shock`, `liquidity_shock`, `signal_misspecification`), and deterministic `RiskLimits` kill switches.
- **Stateful Paper Trading & Auto-Rollback:** `PaperTradingManager` (`paper.py`) provides idempotent restart/replay bar ingestion, latency/spread/impact/borrow/volume-participation fill modeling, stale-provider-outage circuit breakers, and automatic drawdown-triggered rollback.
- **Versioned Registry, Schema Migration & Recovery:** Atomic promotion, rejection of unqualified candidates, instant rollback, automatic SQLite `v1 -> v2` schema migration, and verified SQLite + HMAC-key backup/restore.
- **Security, API, CLI & Zero-CDN Web Console:** RBAC Bearer authentication (`admin`, `researcher`, `viewer`), prompt-injection/XSS input sanitization, HMAC-SHA256 tamper-evident audit chain, FastAPI HTTP server + self-contained Web Console (`GET /`), CLI (`trading-agent`), and Python SDK.

[Technical Specification](docs/SPECIFICATION.md) · [Evaluation](docs/EVALUATION.md) · [Runbook](docs/RUNBOOK.md) · [Requirements](docs/REQUIREMENTS.md)

## Quickstart & Verification

```sh
uv sync --locked --python 3.12
uv run ruff check .
uv run ruff format --check .
uv run pytest -q --cov=self_improving_trading_agent --cov-fail-under=90
uv run python scripts/smoke.py
uv run python scripts/benchmark.py
uv run python scripts/acceptance_drills.py
```

## Owner and License

Owned and maintained by **Dhruv Pratap Singh**. [GitHub](https://github.com/iamdpsingh) · [LinkedIn](https://in.linkedin.com/in/dhruvpratapsingh30) · [Portfolio](https://iamdpsingh.vercel.app/).

[MIT License](LICENSE).

## Complete reference predictors

The [2026-12-05 retraining bundle](examples/retrained-reference-2026-12-05/README.md) contains fresh, complete Ridge, GBM and MLP reference artifacts (`trading-agent-predictor-v1`) with fresh-process reload checks and explicit synthetic-data provenance. Ridge passed the unchanged acceptance gates; no model was activated. Reproduce with `scripts/retrain_reference.py` using fresh output/state paths. This is not migration of a private legacy dataset; none was found in the workspace.
