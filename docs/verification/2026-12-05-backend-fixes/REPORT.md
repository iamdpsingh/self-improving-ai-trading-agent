# Project 81 — seven backend review fixes

Date: 2026-12-05 (Asia/Kolkata).

All seven backend findings in [the original review](../2026-12-05-deep-review/REPORT.md) are addressed by implementation changes and independent regression tests. This closes those findings for the tested local software scope; broader full-project acceptance remains pending. The original browser accessibility and disconnect-state observations are outside this backend fix and remain open.

## Corrections

1. **Deployment authority:** Paper-session drawdown breaches halt only that session. They never call global deployment rollback, even for an active model or an administrator-created session. The explicit administrator rollback endpoint/CLI remains available. Researchers cannot obtain that action through a paper workflow.
2. **Outage accounting:** The received bar marks the held exposure, records loss/PnL and the timestamp, and persists the halt without placing an order or discarding inventory. The independent 100,000-equity / 0.75-long / 100-to-25 fixture now records 43,750 equity with the exposure retained. Restart/replay cannot apply the loss twice. Halted sessions retain valuation as of their last processed timestamp until operator reconciliation.
3. **Causal liquidity:** A trailing 64-bar volume calibration, including the decision bar and excluding future bars, replaces the median over the whole evaluation. Both increasing and decreasing future-volume changes leave the historical execution prefix unchanged.
4. **L2 quantities:** Executed quantity constrains target position before turnover, costs, fill statistics and returns. Empty and thin books cannot produce fictitious full exposure. The original thin-book probe now reports approximately 1.5e-7 fill rate and 1.4325e-9 first net return, rather than full-sized PnL.
5. **Portfolio cash/holdings:** Actual weights drift with asset returns and fees before the next rebalance. Turnover and costs include the trades needed to restore targets. An independent dollar-holdings/cash oracle validates multi-period equity and turnover with zero and positive fees. The original fixture now reports total turnover approximately 1.815942, rather than the entry-only 0.7. `final_weights` represents post-return holdings.
6. **Stress enforcement:** Candidate acceptance and final cumulative-trial checks require all four scenarios to pass and worst drawdown to satisfy the configured bound. The actual seed-21, 2,400-bar mean-reverting latency failure is rejected. Fault-injection regressions cover both killed scenarios and excess drawdown without a kill, across one and multiple search rounds.
7. **Ensemble CV/CPCV:** Every constituent, including nested ensembles and its learned preprocessing, is retrained on each purged training fold. The fixed composition, weights and gain are retained as the candidate recipe; no validation-Sharpe substitutes are used. Regressions verify actual refit calls, reduced training partitions, four CV scores and fifteen CPCV scores. Candidate recipes use JSON-stable metadata so idempotent experiment replay remains identical. This is fold validation of a fixed recipe, not nested validation of the entire adaptive search.

## Compatibility and historical state

`auto_rollback_drawdown` and its historical halt reason remain accepted for compatibility. The response now reports `status=halted`, `rollback_triggered=false` and `rollback_result=null`; the position is not declared liquidated. Operators must use the separate administrator operation when a deployment change is appropriate. Documentation and the operational drill now assert this safer boundary.

No existing private model/session state was migrated or rewritten. Previously erased exposure or overstated PnL cannot be reconstructed without original market and trade records. Earlier validation statuses and saved evaluation scores must be re-evaluated before relying on them. Synthetic reference examples retain their original historical evidence rather than being silently relabelled under the corrected gates.

## Verification

The final `tests/test_review_regressions.py` contains sixteen parameterized cases covering all seven findings, including active/inactive model sessions, restart/replay, volume prefixes, zero/thin books, portfolio fees, killed and non-killed stress failures, cumulative gates, and nested ensemble folds.

Against the archived pre-fix source: **15 failed, 1 passed**. Against the corrected source: **16 passed**. The passing baseline case was the already-rejected empty-volume fill. Raw pre-fix output is retained alongside the final gate logs. The existing original review scripts were also rerun unchanged against the corrected frozen source; all seven observed failure conditions are resolved.

Final matrix results and exact source hashes are recorded in summary.json and source-manifest.json. Each version's command directory contains raw stdout/stderr. The manifest pins the implementation and tests; the report/evidence files added afterward contain no runtime changes. See the project CI workflow for the corresponding checks.

## Limits

Tests use isolated local state and synthetic fixtures. No live trading, external brokerage/data feed, public service deployment or production-scale validation was performed. The existing upstream dependency deprecations and SQLite fixture ResourceWarnings remain separately visible in raw logs. This report does not claim full industrial or profitability acceptance.

Disposable verification environments and caches were created on the Work volume, with numerical workers bounded to one, and removed after evidence capture. Working development environments, user state and data were preserved.

## Final gate results

- Python 3.12: 70 tests passed; 91.21% coverage.
- Python 3.13: 70 tests passed; 91.21% coverage.
- All 18 declared matrix checks passed: lock, installation, lint/format, tests, smoke, benchmark, acceptance drills, dependency audits and builds.
- Tested base: `e8c304a3d7600de08c0d1017f88aeda72742447b` plus the working-tree fixes pinned in source-manifest.json. No captured source changed during verification.
