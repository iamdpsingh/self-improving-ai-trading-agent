# Self-Improving AI Trading Agent — Technical Specification (v0.3)

## Scope & Architecture

Project **81** is an independently runnable trading research, adaptation, validation, paper-simulation, and governance product (MIT licensed, owned by Dhruv Pratap Singh). It implements a closed, auditable improvement loop without authorizing live brokerage routing.

```text
Causal PIT Data (v1 6-feat / v2 14-feat + align_pit_series)
  -> Multi-Round Hypothesis & Model Generator (Rules / Ridge / ElasticNet / HistGBM / PyTorch MLP / WeightedEnsemble)
  -> Realistic Paper Simulator (latency, spread, impact, borrow, volume participation, kill switch)
  -> Purged & Embargoed K-Fold CV + Block-Bootstrap CI + Cumulative DSR + 4-Scenario Stress Battery
  -> Untouched Holdout Gate (single-use SHA-256 lock)
  -> Immutable Versioned Registry (SQLite v2, Promote / Reject / Atomic Rollback)
  -> Stateful PaperTradingManager (idempotent replay, outage halt, auto-rollback)
  -> FastAPI Service + Zero-CDN Web Console (GET /) + CLI + Python SDK + HMAC Audit Chain
```

## Measurable Acceptance Criteria

1. **Causal & Split Integrity:** Strict `available_at <= decision_time`, chronological `train / validation / untouched_holdout` boundaries, `align_pit_series` late-data alignment, SHA-256 holdout digest pinning, automatic rejection of holdout reuse, and shared `compute_feature_matrix` preventing train-serve skew.
2. **Independent Risk Controls:** Position, notional, turnover, volume-participation, and max-drawdown kill switches execute outside the learned/adaptive policy; any violation forces candidate rejection or live paper halt.
3. **Promotion Gate:** Candidate must outperform reference baseline on validation net Sharpe, pass cumulative-trial Deflated Sharpe Ratio, satisfy Purged CV and 4-scenario stress limits (`cost_vol_stress`, `latency_shock`, `liquidity_shock`, `signal_misspecification`), and pass the single-use untouched holdout gate before promotion.
4. **Security, Persistence & Recovery:** RBAC Bearer authentication (`admin`, `researcher`, `viewer`), identifier/text prompt-injection sanitization, HMAC-SHA256 audit log verification, credential redaction, automatic `v1 -> v2` SQLite schema migration, atomic SQLite backup/restore, and instant/auto rollback to prior active versions.
5. **Software & Operational Gates:** `>=90%` test coverage, `ruff check` + `ruff format --check`, `pip-audit`, `uv build`, frozen benchmark evaluation, and 9-drill operational/failure-recovery verification (`scripts/acceptance_drills.py`).

## Limitations & Non-Claims

- Simulation/paper trading only; no live broker order execution or real-market profitability guarantee.
- Evaluated on frozen multi-regime synthetic and operator-supplied datasets; external market calibration requires separate operational data feeds.

## Restore & Data-Only Predictor Guarantees

Restore validates a private staging snapshot (SQLite integrity, foreign keys, exact v2 schema/version and HMAC audit chain) before publishing the database through SQLite's transactional backup API. Invalid backups and interrupted publication leave the live database and audit key unchanged.

Predictors use data-only schemas (`trading-agent-predictor-v1` for 6-feature compatibility; `trading-agent-predictor-v2` for variable-feature and `weighted_ensemble` / `sklearn_elastic_net` artifacts) with zero `pickle` or executable code deserialization. `TradingAgentEngine(db).predict(model_id, version, rows)` reloads checksum-verified state without retraining.
