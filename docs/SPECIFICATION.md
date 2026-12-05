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
