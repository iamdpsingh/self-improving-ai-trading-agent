# Self-Improving AI Trading Agent — Technical Specification (v0.2)

## Scope & Architecture

Project **81** is an independently runnable trading research, adaptation, validation, and paper-simulation product (MIT licensed, owned by Dhruv Pratap Singh). It implements a closed, auditable improvement loop without authorizing live brokerage routing.

```text
Causal PIT Data -> Hypothesis & Model Generator (Rules / HistGBM / Ridge / PyTorch MLP)
  -> Realistic Paper Simulator (1-bar lag, slippage, impact, borrow)
  -> Independent Risk Guard (position/notional/drawdown kill switch)
  -> Purged CV + Deflated Sharpe + Untouched Holdout Gate
  -> Immutable Versioned Registry (Promote / Reject / Atomic Rollback)
  -> FastAPI Service + CLI + Python SDK + HMAC Audit Chain
```

## Measurable Acceptance Criteria

1. **Causal & Split Integrity:** Strict `available_at <= decision_time`, chronological `train / validation / untouched_holdout` boundaries, SHA-256 holdout digest pinning, and automatic rejection of holdout reuse.
2. **Independent Risk Controls:** Position, notional, turnover, and max-drawdown kill switches execute outside the learned/adaptive policy; any violation forces candidate rejection.
3. **Promotion Gate:** Candidate must outperform reference baseline on validation net Sharpe, pass Deflated Sharpe multiple-testing threshold, satisfy drawdown/stress limits across volatility/cost stress scenarios, and pass the untouched holdout check before promotion.
4. **Security, Persistence & Recovery:** RBAC Bearer authentication (`admin`, `researcher`, `viewer`), HMAC-SHA256 audit log verification, credential redaction, atomic SQLite backup/restore, and rollback to prior active versions.
5. **Software & Operational Gates:** `>=90%` test coverage, `ruff`, `pip-audit`, `uv build`, frozen benchmark evaluation, and measured latency/throughput budgets.

## Limitations & Non-Claims

- Simulation/paper trading only; no live broker order execution or real-market profitability guarantee.
- Evaluated on frozen multi-regime synthetic and operator-supplied datasets; external market calibration requires separate operational data feeds.


## Restore safety correction — 2026-12-05

Restore validates a private staging snapshot (SQLite integrity, foreign keys, exact schema/version and HMAC audit chain) before publishing the database through SQLite's transactional backup API. Invalid backups and interrupted publication leave the live database and audit key unchanged. Restore accepts backups belonging to the existing audit-key identity; it never swaps the live key as part of database publication. A backup with a different key is rejected. Disaster recovery on a new host requires securely provisioning the original private audit key before opening the workspace. Keep keys and backups outside Git.

## Promotion, inference and data corrections — 2026-12-05

The HTTP improvement loop obtains activation authority from the authenticated role. Researchers can evaluate and persist `validated` candidates but cannot activate them. `acceptance_passed` reports statistical acceptance separately from `promoted`. An admin can promote a validated candidate or automatically activate a passing admin-run experiment. Client-supplied actor/config fields cannot grant activation authority. Direct Python/CLI callers remain trusted local operators; `run_improvement_loop(..., allow_promotion=False)` explicitly requests evaluation without activation.

New predictors use the data-only `trading-agent-predictor-v1` schema. Ridge coefficients/intercept, full fitted GBM trees/baseline, MLP weights/biases, training normalization and output gain are persisted. Reloaded predictions must match evaluated signals before persistence. `TradingAgentEngine(db).predict(model_id, version, rows)` reloads checksum-verified state without training; rows use the six-feature order returned by `build_features_and_splits()`. Promotion/rollback reject legacy incomplete artifacts; those candidates require retraining with fresh evaluation data rather than fabricated reconstruction of missing state.

Each observation is used at its close timestamp. Both timestamps must be valid timezone-aware instants, normalized to fixed-precision UTC. Any bar published after its close decision is rejected before training; an upstream point-in-time adapter must align late data to a valid later decision clock. Synthetic dates use real calendar arithmetic. These software controls do not establish empirical profitability.
