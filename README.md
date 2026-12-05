# Self-Improving AI Trading Agent

Component/project **81** of the Global Financial Intelligence & Quantitative Trading Platform — a full standalone trading research, self-improvement, validation, and paper-simulation product.

## Capabilities

- **Closed Self-Improvement Loop:** Discovers and trains candidate policies (`Ridge`, `HistGradientBoostingRegressor`, `PyTorch MLP`) strictly on causal trailing features and chronological `train / validation / untouched_holdout` splits.
- **Anti-Overfitting & Independent Risk Controls:** Enforces untouched holdout SHA-256 single-use locks, Deflated Sharpe Ratio (DSR) multiple-testing penalties, `2.5x` cost / `1.5x` volatility stress testing, and deterministic position/turnover/drawdown kill switches (`RiskLimits`).
- **Versioned Registry, Rollback & Recovery:** Atomic promotion, rejection of unqualified candidates, instant rollback to prior active versions, and verified SQLite + HMAC-key backup/restore.
- **Security & Interfaces:** RBAC Bearer API (`admin`, `researcher`, `viewer`), HMAC-SHA256 tamper-evident audit chain, FastAPI HTTP server, CLI (`trading-agent`), and Python SDK.

[Technical Specification](docs/SPECIFICATION.md) · [Evaluation](docs/EVALUATION.md) · [Runbook](docs/RUNBOOK.md) · [Requirements](docs/REQUIREMENTS.md)

## Quickstart & Verification

```sh
uv sync --locked --python 3.12
uv run ruff check .
uv run pytest -q --cov=self_improving_trading_agent --cov-fail-under=90
uv run python scripts/smoke.py
uv run python scripts/benchmark.py
```

## Owner and License

Owned and maintained by **Dhruv Pratap Singh**. [GitHub](https://github.com/iamdpsingh) · [LinkedIn](https://in.linkedin.com/in/dhruvpratapsingh30) · [Portfolio](https://iamdpsingh.vercel.app/).

[MIT License](LICENSE).

## Complete reference predictors

The [2026-12-05 retraining bundle](examples/retrained-reference-2026-12-05/README.md) contains fresh, complete Ridge, GBM and MLP reference artifacts with fresh-process reload checks and explicit synthetic-data provenance. Ridge passed the unchanged acceptance gates; no model was activated. Reproduce with `scripts/retrain_reference.py` using fresh output/state paths. This is not migration of a private legacy dataset; none was found in the workspace.
