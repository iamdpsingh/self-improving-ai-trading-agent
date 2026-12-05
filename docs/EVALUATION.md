# Evaluation Report — Self-Improving AI Trading Agent (v0.2)

- **Frozen Regimes Tested (`scripts/benchmark.py`):**
  1. `predictable_momentum` (260 bars, seed 11)
  2. `mean_reverting` (260 bars, seed 12)
  3. `crisis_shift` (260 bars, seed 13, volatility/drift regime break)
- **Promotion Gate Checks:** Requires positive validation Sharpe improvement over fixed `baseline_momentum`, `DSR >= min_dsr` (multiple-testing adjusted across all 3 candidate families), `0` risk limit breaches under `RiskLimits`, passing `2.5x` cost / `1.5x` vol stress test, and single-use untouched holdout verification.
- **Adversarial & Operational Checks:** Holdout reuse rejection, severe-drawdown kill switch, RBAC permission boundaries (`viewer` vs `researcher` vs `admin`), HMAC-SHA256 audit chain integrity, and SQLite backup/restore verification.
