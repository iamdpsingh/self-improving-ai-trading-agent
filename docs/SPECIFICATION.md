# Self-Improving AI Trading Agent — Technical Specification (v0.3)

## Scope & Architecture

Project **81** is an independently runnable trading research, adaptation, multi-asset portfolio optimization, validation, paper-simulation, and governance product (MIT licensed, owned by Dhruv Pratap Singh). It implements a closed, auditable improvement loop without live exchange/market-data APIs or live brokerage routing.

```text
Local Read-Only PIT Adapters (CSV / JSON / SQLite) + Synthetic/Operator Bars
  -> Causal PIT Data (v1 6-feat / v2 14-feat + align_pit_series)
  -> Multi-Round Hypothesis & Model Generator (Rules / Ridge / ElasticNet / HistGBM / PyTorch MLP / Temporal Attention / WeightedEnsemble)
  -> Realistic Paper & Simulated L2 Book Execution (latency, spread, impact, borrow, volume participation, kill switch)
  -> Purged CV + CPCV/PBO + Rolling Walk-Forward + Block-Bootstrap CI + Cumulative DSR + 4-Scenario Stress Battery
  -> Multi-Asset Cross-Sectional Portfolio Optimizer (shrinkage cov, dollar/factor neutralization, turnover penalty)
  -> Untouched Holdout Gate (single-use SHA-256 lock)
  -> Immutable Versioned Registry (SQLite v2 WAL, StorageBackend protocol, Promote / Reject / Atomic Rollback)
  -> Stateful PaperTradingManager (idempotent replay, outage marking, session-scoped drawdown halt)
  -> FastAPI Service + Zero-CDN Web Console (GET /) + CLI + Python SDK + HMAC Audit Chain
```

## Measurable Acceptance Criteria

1. **Causal & Split Integrity:** Strict `available_at <= decision_time`, chronological `train / validation / untouched_holdout` boundaries, `align_pit_series` late-data alignment, SHA-256 holdout digest pinning, automatic rejection of holdout reuse, and shared `compute_feature_matrix` preventing train-serve skew.
2. **Independent Risk & Portfolio Controls:** Position, notional, turnover, volume-participation, concentration (`max_asset_weight`), neutrality (`market_neutral` + factor projection), and max-drawdown kill switches execute outside the learned/adaptive policy.
3. **Promotion Gate:** Candidate must outperform reference baseline on validation net Sharpe, pass cumulative-trial Deflated Sharpe Ratio, satisfy Purged CV / optional CPCV `pbo <= max_pbo` and 4-scenario stress limits, and pass the single-use untouched holdout gate before promotion.
4. **Security, Persistence & Recovery:** RBAC Bearer authentication (`admin`, `researcher`, `viewer`), identifier/text prompt-injection sanitization, path-safe read-only adapter resolution (`safe_resolve_data_path`), HMAC-SHA256 audit log verification, SQLite WAL + `v1 -> v2` schema migration, atomic SQLite backup/restore, and administrator-controlled deployment rollback. Paper sessions cannot roll back global deployments.
5. **Software & Operational Gates:** `>=90%` test coverage, `ruff check` + `ruff format --check`, `pip-audit`, `uv build`, frozen benchmark evaluation, and 10-drill operational/failure-recovery verification (`scripts/acceptance_drills.py`).

## Limitations & Non-Claims

- **No live market-data or broker APIs:** Live exchange/data-vendor API connectors (FIX/WebSocket/Polygon/Alpaca) and live order routing are intentionally skipped. All inputs come from local read-only historical files (`CSVBarAdapter`, `JSONBarAdapter`, `SQLiteBarAdapter`), operator payloads, or deterministic synthetic regimes.
- **Simulated L2 depth:** `build_synthetic_l2_book` models bar-derived depth ladders for slippage sensitivity testing, not live exchange L2/L3 order-book feeds.
- **Single-node SQLite default:** SQLite runs in WAL mode behind the `StorageBackend` protocol; multi-worker high-concurrency deployments can implement an external backend (e.g., Postgres/TimescaleDB) against that boundary.
- Evaluated on synthetic and operator-supplied datasets; neither autonomous research nor backtest results guarantee future profitability.
