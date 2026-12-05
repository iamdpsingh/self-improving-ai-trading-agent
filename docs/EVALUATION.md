# Evaluation Report — Self-Improving AI Trading Agent (v0.3)

- **Frozen Regimes (`scripts/benchmark.py` & `data.py`):**
  1. `predictable_momentum`
  2. `mean_reverting`
  3. `crisis_shift` (volatility/drift regime break)
  4. `random_walk` (honest candidate rejection baseline)
  5. `volatility_clustering` (GARCH-like conditional heteroskedasticity)
  6. `flash_crash` (sharp drawdown shock & recovery)
- **Promotion & Anti-Overfitting Gates:** Positive validation Sharpe improvement over fixed `baseline_momentum`, cumulative-trial `DSR >= min_dsr`, Purged & Embargoed K-Fold CV checks, optional Combinatorial Purged CV (`combinatorial_purged_cv`) + Probability of Backtest Overfitting (`pbo <= max_pbo`), rolling/expanding walk-forward verification (`run_walk_forward`), `0` risk limit breaches under `RiskLimits`, 4-scenario `run_stress_battery`, multi-seed stability, and single-use untouched holdout verification.
- **Operational, Adversarial & Recovery Drills (`scripts/acceptance_drills.py`):**
  1. Multi-round `v2` adaptive self-improvement (`max_rounds >= 2`, cumulative DSR adjustment, `temporal_attention`)
  2. Untouched holdout reuse rejection
  3. Pure random-walk failed adaptation rejection
  4. Measured `/v1/predict` latency (`p50`/`p95` ms) & `PaperTradingManager` throughput (bars/sec)
  5. Paper trading process restart/replay idempotency (`bar_ts` deduplication)
  6. Stale-market-data / provider outage circuit-breaker halt
  7. Paper drawdown halt without changing the global active deployment
  8. SQLite WAL + HMAC-key backup/restore drill
  9. HMAC-SHA256 audit chain integrity verification
  10. Multi-asset cross-sectional portfolio evaluation, walk-forward retraining, and local read-only PIT adapter (`JSONBarAdapter`) ingestion drill (no live/external API calls)

## Review regression coverage

`tests/test_review_regressions.py` covers indirect researcher rollback attempts against active and inactive models; outage loss marking, inventory preservation and restart/replay; historical-prefix invariance under future volume changes; empty and thin L2 book execution; a separate cash-and-holdings portfolio oracle with and without fees; actual failed latency stress and cumulative-gate rejection; and real constituent refits for flat and nested ensemble CV/CPCV. The original review remains archived in `docs/verification/2026-12-05-deep-review/REPORT.md`; its findings describe the pre-fix source.
