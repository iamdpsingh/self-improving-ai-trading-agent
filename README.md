# Self-Improving AI Trading Agent

Component/project **81** of the Global Financial Intelligence & Quantitative Trading Platform — a standalone trading research, self-improvement, validation, multi-asset portfolio optimization, paper-trading, and governance console project in development.

> **Note:** All validations run strictly on synthetic/operator-supplied datasets in paper/simulation mode; live market-data feeds, external exchange/broker APIs, and live trading or production service deployments are intentionally skipped/disabled.

> **Acceptance status (2026-12-05):** The seven backend defects from the [independent deep review](docs/verification/2026-12-05-deep-review/REPORT.md) are fixed and covered by [16 regression cases and the final verification matrix](docs/verification/2026-12-05-backend-fixes/REPORT.md). The [dashboard contrast, keyboard access and disconnect-state findings are also fixed](docs/verification/2026-12-05-dashboard-fixes/REPORT.md). Broader full-project acceptance remains pending; these checks do not certify production readiness.

## Capabilities

- **Iterative Closed Self-Improvement Loop:** Discovers, evaluates, and refines candidate policies (`Ridge`, `ElasticNet`, `HistGradientBoostingRegressor`, `PyTorch MLP`, `PyTorch Temporal Attention`, and `WeightedEnsemble`) across multi-round hypothesis generation (`max_rounds=1..5`) strictly on causal trailing `v1` (6-feature) or `v2` (14-feature) point-in-time inputs and chronological `train / validation / untouched_holdout` splits.
- **Anti-Overfitting, CPCV & Walk-Forward:** Enforces single-use SHA-256 untouched holdout locks, Purged & Embargoed K-Fold CV (`cv.py`), **Combinatorial Purged Cross-Validation (CPCV) & Probability of Backtest Overfitting (PBO)**, expanding/rolling **walk-forward retraining**, block-bootstrap Sharpe confidence intervals, cumulative-trial Bailey & López de Prado Deflated Sharpe Ratio (DSR), 4-scenario stress battery, and deterministic `RiskLimits` kill switches.
- **Multi-Asset Cross-Sectional Portfolio Layer (`portfolio.py`):** Universe timestamp alignment, diagonal-shrinkage covariance (`shrunk_covariance`), dollar & beta/factor neutralization (`neutralize_weights`), turnover-penalized projected-gradient mean-variance optimization (`optimize_portfolio_weights`), and walk-forward portfolio backtesting (`evaluate_portfolio`).
- **Local Read-Only Historical PIT Adapters (`adapters.py`) & Simulated Microstructure:** Pluggable `CSVBarAdapter`, `JSONBarAdapter` (JSON/JSONL), and `SQLiteBarAdapter` (`?mode=ro`) with symlink/path-traversal protection and PIT alignment (no live/external API feeds required), plus synthetic bar-derived L2 order-book depth slippage modeling (`simulator.py`) and stateful idempotent `PaperTradingManager` (`paper.py`) with outage valuation and session-scoped drawdown halts.
- **Security, WAL Persistence & Zero-CDN Web Console:** SQLite WAL mode with `StorageBackend` protocol & automatic `v1 -> v2` schema migration, RBAC Bearer authentication (`admin`, `researcher`, `viewer`), prompt-injection/XSS sanitization, HMAC-SHA256 audit chain, atomic backup/restore, FastAPI HTTP server + self-contained Web Console (`GET /`), CLI (`trading-agent`), and Python SDK.

[Technical Specification](docs/SPECIFICATION.md) · [Evaluation](docs/EVALUATION.md) · [Runbook](docs/RUNBOOK.md) · [Requirements](docs/REQUIREMENTS.md)

## Setup

**Prerequisites:** Python `>=3.12` and [`uv`](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/iamdpsingh/self-improving-ai-trading-agent.git
cd self-improving-ai-trading-agent
uv sync --locked --python 3.12
```

Initialize the private workspace (creates `.local/trading_agent/agent.db`, HMAC `audit.key`, RBAC `auth.json`, and writes your `0600` role tokens for local testing):

```sh
uv run trading-agent init --write-tokens .local/trading_agent/tokens.json
```

> Keep `.local/trading_agent/tokens.json`, `audit.key`, and backups outside Git. Three RBAC roles are created: `admin` (full control including promote/rollback/backup), `researcher` (run experiments, CPCV, walk-forward, portfolio, paper trading), and `viewer` (read-only models, experiments, predict, telemetry, audit).

## Running the Web Console & API

Start the FastAPI server and zero-CDN Web Console:

```sh
uv run trading-agent serve --port 8081
```

1. Open `http://127.0.0.1:8081/` in your browser.
2. Copy the `admin` (or `researcher`) Bearer token from `.local/trading_agent/tokens.json` and paste it into the token box in the top header.
3. Use the 5 interactive console panels:
   - **Governance & Model Registry:** inspect candidate/active versions, promote `validated` models (`admin`), or trigger atomic rollback.
   - **Self-Improvement Loop & Hypothesis Explorer:** run single-round (`v1`) or multi-round (`v2`, `max_rounds=2..5`) discovery across regimes, compare Sharpe vs. `baseline_momentum`, DSR, Purged CV, and stress drawdowns.
   - **Paper Trading & RiskGuard Monitor:** create a paper session pinned to a model version, step bars through the simulator, inspect the live equity/drawdown curves and order ledger, and observe circuit breakers (`stale_market_data_outage`, `max_drawdown_breached`, `auto_rollback_drawdown`).
   - **Multi-Asset Portfolio, CPCV & Walk-Forward:** run cross-sectional dollar-neutral portfolio optimization, inspect Combinatorial Purged CV PBO scores, and review rolling walk-forward OOS Sharpe windows.
   - **Telemetry & Audit Chain:** check API p50/p95 latency and verify the HMAC-SHA256 audit log chain.

## How to Work With It (CLI & SDK Workflows)

### 1. Generate synthetic data & run a self-improvement experiment

```sh
uv run trading-agent generate-data --out .local/bars.json --regime predictable_momentum --count 260 --seed 7
```

Create `.local/req.json` containing `{"dataset": <bars.json>, "config": {"experiment_id": "exp-001", "feature_version": "v2", "max_rounds": 2, "min_sharpe_improvement": 0.05, "min_dsr": 0.5}}`, then run:

```sh
uv run trading-agent run-loop --file .local/req.json
uv run trading-agent experiments
uv run trading-agent models
```

- Candidates must pass all four stress scenarios and configured CV/CPCV gates; ensembles refit their constituent models within each required fold.
- Holdout splits are SHA-256 pinned in `claimed_holdouts`; re-running against the same holdout partition is automatically blocked.

### 2. Run CPCV/PBO, Walk-Forward & Multi-Asset Portfolio Evaluation

```sh
uv run trading-agent cpcv --file .local/req.json --feature-version v2
uv run trading-agent walk-forward --file .local/req.json --train-window 60 --test-window 20
uv run trading-agent portfolio-eval --file .local/portfolio.json
```

### 3. Load Local Historical OHLCV Data (No Live APIs)

Place historical CSV, JSON/JSONL, or SQLite files under `.local/trading_agent/datasets/` (or pass `--data-dir`), then validate and align causality (`available_at <= timestamp`) with:

```sh
uv run trading-agent ingest --adapter csv --file bars.csv --symbol MY_SYM --align-late --out .local/ingested.json
```

### 4. Stateful Paper Trading, Rollback & Backup/Restore

```sh
uv run trading-agent paper-start --session-id paper-1 --model-id temporal_attention --version 1
uv run trading-agent paper-step --session-id paper-1 --file .local/bars.json
uv run trading-agent rollback
uv run trading-agent backup --out .local/backup
uv run trading-agent restore --file .local/backup
uv run trading-agent audit
uv run trading-agent telemetry
```

### 5. Python SDK Example

```python
from self_improving_trading_agent import (
    AgentDatabase,
    PaperTradingManager,
    TradingAgentEngine,
    generate_regime_bars,
)

db = AgentDatabase(".local/trading_agent")
engine = TradingAgentEngine(db)
bars = generate_regime_bars(count=260, seed=7, regime="predictable_momentum")

summary = engine.run_improvement_loop(
    {"symbol": "MOM", "bars": bars},
    {
        "experiment_id": "sdk-exp-1",
        "feature_version": "v2",
        "max_rounds": 2,
        "min_sharpe_improvement": 0.05,
        "min_dsr": 0.50,
    },
)
print(summary["selected_model"], summary["promoted"])
```

## Verification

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

## Owner and License

Owned and maintained by **Dhruv Pratap Singh**. [GitHub](https://github.com/iamdpsingh) · [LinkedIn](https://in.linkedin.com/in/dhruvpratapsingh30) · [Portfolio](https://iamdpsingh.vercel.app/).

[MIT License](LICENSE).

## Complete reference predictors

The [2026-12-05 retraining bundle](examples/retrained-reference-2026-12-05/README.md) contains fresh, complete Ridge, GBM and MLP reference artifacts (`trading-agent-predictor-v1`) with fresh-process reload checks and explicit synthetic-data provenance. Ridge passed the unchanged acceptance gates; no model was activated. Reproduce with `scripts/retrain_reference.py` using fresh output/state paths. This is not migration of a private legacy dataset; none was found in the workspace.

## Exact financial execution audit (v0.4)

[Execution-ledger workflow](docs/EXACT_LEDGER.md) adds an independent decimal/rational FIFO audit through SDK, CLI and a host-policy-controlled API. It supports cash, signed fills/fees, record-time dividend entitlements, splits and explicit market/FX valuation. Missing/stale evidence stays unavailable. Existing scientific paper sessions remain preserved pending an explicit canonical-fill migration.

## Audit key recovery

Create each backup in a new private directory. Reusing a destination or redirecting it through a symlink fails. Store backups securely because they include the audit key. A partial backup directory after an interruption should be set aside and a fresh destination used.

The database and its original 32-byte key must stay together. If either is missing, stop the service and recover the original pair from trusted storage. Keep the key private (0600). Never substitute a newly generated key. An open session rejects key changes. Reopen and verify the audit chain after recovery. This check cannot authenticate a replacement database and key supplied together by a compromised host.

Run `uv run --locked pytest tests/test_key_integrity.py tests/test_restore_regressions.py` for key-loss, permissions, overwrite and recovery checks.

## Exact paper execution

[Replay a quote tape and audit simulated fills](docs/EXACT_LEDGER.md#exact-cash-only-paper-execution) with the independent cash and FIFO ledger.
