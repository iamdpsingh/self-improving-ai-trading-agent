# Project 81 — independent deep review

Reviewed on 2026-12-05 (Asia/Kolkata). Project: Self-Improving AI Trading Agent.

## Verdict

**Full-project acceptance is blocked. Seven substantive backend defects were independently reproduced.** The existing software gates pass, but they do not establish the correctness of promotion, execution accounting, liquidity modelling or all access boundaries. No project source was modified, committed or pushed during this review.

## Tested source and evidence

- Base HEAD: `e577b54ecddb6289f265b37b7f92ab53f9189add`, with the existing dirty working tree, including untracked adapters, portfolio module and institutional tests. This is not a clean commit certification.
- [source-manifest.json](source-manifest.json) records every captured file hash and initial git status. [tested-source.zip](tested-source.zip) is the definitive frozen source, including untracked files; [snapshot.patch](snapshot.patch) only covers tracked changes.
- Archive SHA-256: `e87954170640316008ba7f16b2ab9ae01b40f2aefc72d542ce575aaaccba1f42`.
- The final comparison found only README.md changed externally after capture; no captured implementation or test files changed. See [source-comparison-final.json](source-comparison-final.json). Findings and line numbers refer to the frozen archive.
- [summary.json](summary.json) contains the commands, exit codes and durations of all 18 declared gates. Separate command folders retain stdout/stderr. These gates all passed.
- Python 3.12 and 3.13 each passed **54 tests**, with **90.89% coverage**. Lock verification, Ruff lint/format, smoke, benchmark, acceptance drills, dependency audit and package builds passed. Python 3.13 emitted eight unclosed SQLite ResourceWarnings and two dependency deprecation warnings; these are not evidence of a confirmed production connection leak.
- Independent probes use temporary isolated state and synthetic inputs. Fixed model fixtures isolate accounting and authorization behavior; they are not claimed to be trained or empirically validated trading models. No real accounts, live orders, production credentials or existing model state were used.

## Confirmed backend findings

### 1. P1 — A researcher can indirectly change the global deployment through paper rollback

Source: `src/self_improving_trading_agent/api.py:421`, `api.py:467`, `paper.py:425`.

A researcher's direct `POST /v1/rollback` returns 403. The same role can create and step a paper session, whose drawdown handler calls `engine.rollback(actor=actor)` against the global deployment without checking rollback authority or separating the paper-session risk action from deployment administration.

Independent fixture: an administrator installs and activates two complete models; a researcher creates a paper session, processes two flat bars at 100 and a shock bar at 25. All paper calls return 200. The global active deployment changes from `fixture-new` to `fixture-old`, attributed to `researcher`, although direct rollback is forbidden. This is an observed administrative boundary bypass through a permitted workflow.

Required correction: define the explicit scope and authority of automatic rollback. A researcher-controlled paper session should halt its own execution; global deployment changes require an authorized service/admin policy tied to the deployment being monitored. Test direct and indirect paths, including sessions that use an inactive model.

Evidence: `researcher_global_rollback` in [independent-backend-results.json](independent-backend-results.json); reproducer [probes_backend.py.txt](probes_backend.py.txt).

### 2. P1 — A market-data outage erases exposure without recording losses or a closing trade

Source: `src/self_improving_trading_agent/paper.py:253–273`.

The stale-gap branch sets `position=0` and exits before processing the supplied quote. It neither values the existing exposure nor records an actual closing fill. Equity remains at its pre-outage value.

Independent fixture: equity 100,000, long exposure 0.75 and last close 100; the next received close is 25 after an 11-day gap. The response is halted, position 0, equity **100,000**, processed_count 0 and orders empty. Marking that previously held exposure at the received quote yields **43,750** before any exit fee. Even if a stale quote cannot be used for valuation, the held exposure must remain represented as unresolved rather than being erased.

Required correction: separate “stop new orders” from “position closed”; preserve held inventory and explicitly mark valuation freshness. Record any actual liquidation and reconcile PnL, fees and inventory. Test outage, reconnection, restart and unavailable-liquidation paths.

Evidence: `outage_exposure_erased` in [independent-backend-results.json](independent-backend-results.json).

### 3. P1 — Future volume changes historical fills and returns

Source: `src/self_improving_trading_agent/simulator.py:229–236`, `simulator.py:280`.

The simulator computes median volume over the entire evaluation vector and uses it to size fills at every earlier step. This introduces future information into historical execution.

Independent prefix test: two 30-bar inputs have identical first ten signals, returns and volumes; only the last twenty volumes change from 100 to 100,000. The first net return changes from **0.005** to **0.000005**. Historical prefixes must agree when only future inputs differ.

Required correction: use a declared causal liquidity estimate based on available history or a predeclared training calibration. Add prefix-invariance tests covering fills, returns and stress results.

Evidence: `future_volume_changes_past` in [independent-backend-results.json](independent-backend-results.json).

### 4. P1 — L2 execution discards partial-fill quantities

Source: `src/self_improving_trading_agent/simulator.py:291–312`.

The L2 helper returns `filled_fraction`, but the strategy simulator uses only its slippage. Target exposure, return calculation, turnover and the reported fill ratio remain based on the pre-L2 fill.

Independent thin-book fixture: volume 0.001 and reference notional 100,000 yield a direct book fill fraction of about **0.00000015**. The strategy simulator nevertheless reports **fill_rate=1.0** and first net return **0.00955**, reflecting essentially full exposure.

Required correction: apply the executable delta before calculating position, costs, PnL and fill statistics, with explicit handling of unfilled quantity. Verify conservation across helper and integrated execution, including empty books and closing orders.

Evidence: `l2_partial_fill_ignored` in [independent-backend-results.json](independent-backend-results.json).

### 5. P2 — Constant portfolio weights conceal the turnover needed to rebalance

Source: `src/self_improving_trading_agent/portfolio.py:415–432`.

The portfolio simulator calculates turnover against the previous target weights and sets `prev_w=target_w` after applying asset returns. It never updates pre-trade weights for the price moves. Reapplying constant target weights therefore performs implicit rebalancing without counting or charging those trades.

Independent fixture: two assets return +5% and -5% per period with constant optimized weights +0.35 and -0.35. Across 34 evaluated periods, reported total turnover is only **0.7**, the initial entry. After the first return, self-financing weights drift to approximately **+0.35507246 / -0.32125604**; restoring the target requires an additional **0.03381643** turnover at the next rebalance. Positive transaction costs would consequently be understated.

Required correction: maintain holdings/cash or correctly drift weights after returns and costs, then rebalance from those actual pre-trade weights. Validate with a hand-calculated multi-period oracle and positive fees.

Evidence: `portfolio_free_rebalance` in [independent-backend-results.json](independent-backend-results.json).

### 6. P1 — A failed four-scenario stress battery does not prevent promotion

Source: `src/self_improving_trading_agent/loop.py:683`, `loop.py:765–777`; final cumulative gate also checks only the legacy stress metrics. Specification: `docs/SPECIFICATION.md:24` requires four-scenario stress limits.

The battery is calculated and reported, but its `any_killed` / `all_passed` result is omitted from acceptance. The gate checks the separate legacy cost/volatility stress only.

A non-mocked counterexample uses `generate_regime_bars(count=2400, seed=21, regime="mean_reverting")`, candidate family `ridge_alpha` and default thresholds. The model is **promoted=true** although the latency-shock scenario is **killed=true**, has `risk_violations=1`, `kill_reason=max_drawdown_breached`, Sharpe approximately **-2.1092** and drawdown **0.2022583**. The reported battery says `all_passed=false`. An additional fault-injection probe independently confirms the missing enforcement; the real synthetic scenario establishes the result without mocking the gate.

Required correction: enforce all required scenario outcomes consistently at candidate acceptance and final promotion. Add a regression asserting no deployment change when any required scenario fails; preserve rejection reasons in persisted evidence.

Evidence: [probe_stress.py.txt](probe_stress.py.txt), [independent-stress-results.json](independent-stress-results.json).

### 7. P1 — Weighted ensembles pass requested CV/PBO gates without evaluating folds

Source: `src/self_improving_trading_agent/loop.py:690–699`, `loop.py:724–739`, `loop.py:765–777`.

For weighted ensembles, the code substitutes ordinary validation Sharpe for cross-validation metrics, sets `positive_fold_ratio=1` if that Sharpe is positive, and sets `pbo=0` without running CPCV. These fabricated success values are accepted by the same gates used for genuinely evaluated candidates.

Independent probe trains actual ridge and elastic-net base models on the deterministic mean-reverting fixture and evaluates their weighted ensemble with `enable_cpcv=true`, `max_pbo=0`, `min_positive_folds=1` and `min_cv_sharpe=0`. It returns **validation_passed=true**, **folds=0**, **n_combinations=0**, empty fold/OOS score arrays, **positive_fold_ratio=1** and **pbo=0**. This proves bypass at candidate acceptance; this probe does not claim a separate final deployment was performed.

Required correction: retrain/evaluate the entire ensemble construction within each required fold, including selection and weights. If unsupported, mark that evaluation unavailable and reject when the corresponding gate is required. Never substitute a successful numeric score for an evaluation that did not run.

Evidence: [probe_ensemble.py.txt](probe_ensemble.py.txt), [independent-ensemble-results.json](independent-ensemble-results.json).

## Dashboard browser check

Real Chromium checks ran against an isolated loopback server at desktop 1440×1000 as admin and mobile 390×844 as viewer. [browser-results.json](browser-output/browser-results.json) records the observations; [desktop screenshot](browser-output/desktop.png), [mobile screenshot](browser-output/mobile.png).

Observed passes:

- Dashboard HTTP 200; unauthenticated model access 401; direct viewer rollback 403.
- Viewer rollback control disabled; admin control enabled.
- The controlled stored HTML payload renders as text: no injected image element and no executed event handler. No JavaScript runtime errors or external network requests were observed.
- No document-level horizontal viewport overflow at either tested width; contained tables scroll.
- Disconnect removes the token from sessionStorage and clears the password input.

Additional issues:

- **P2 accessibility:** axe reported insufficient contrast on 37 nodes in each viewport and scrollable-region keyboard-focus problems on one desktop and seven mobile regions. Raw results retain the exact selectors, measured ratios and expected minimums. This is automated evidence for these sampled states, not a full WCAG audit or a Safari browser run.
- **P2 session privacy/UX:** previously loaded model data remains visible after Disconnect. Credentials are cleared, but disconnect does not clear rendered sensitive state. Clear or lock that state on sign-out and test shared-browser behavior.
- Response hardening includes no-store, nosniff, DENY framing and no-referrer. No CSP header was present. The HTML injection test passed; lack of CSP alone is not reported as a demonstrated XSS exploit.

Modern Web Guidance's security guide was consulted for this review; no frontend implementation was changed.

## Coverage and limits

| Area | Evidence and outcome |
| --- | --- |
| Installation/dependencies/package | Locked installation, dependency audits and builds pass on tested interpreters. |
| Existing functional/API/CLI/regression suite | 54 tests pass per interpreter; 90.89% coverage. |
| Recovery, audit and acceptance drills | Existing scripts pass; those passes do not override the independent failing paths. |
| Promotion and validation controls | Stress-battery and ensemble CV bypasses independently reproduced. |
| Causal data/execution modelling | Future-volume dependence and discarded L2 fill quantities independently reproduced. |
| Paper state/access boundaries | Outage-accounting failure and indirect global rollback independently reproduced. |
| Portfolio accounting | Missing weight-drift rebalance turnover independently reproduced. |
| Browser UI/security/accessibility | Sampled desktop/mobile auth and injection checks pass; accessibility and disconnect-state issues remain. |
| Empirical strategy/model quality | Synthetic tests only; no profitability or real-market quality certification. |
| External providers/integration/operations | No real broker/feed, full 80-component integration, production load, multi-node operation, live trading or public deployment was tested. |

## Reproduction and cleanup

The frozen archive contains source files at its root. Extract to a new directory, use the project's compatible locked development environment, and set `PYTHONPATH` to that extracted directory's `src`. Run each retained probe from this evidence directory. Bound numerical workers (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`). The probe scripts place all state in disposable directories beside themselves. Browser reproduction additionally needs compatible Playwright/axe packages and a Chromium binary; temporary browser dependencies used for this review were removed afterward.

Probe commands: `python probes_backend.py.txt`, `python probe_stress.py.txt`, `python probe_ensemble.py.txt`; browser controller: `python browser_fixture.py.txt` with its documented paths in the script. Full gate commands and original paths are preserved in summary.json. Source extraction is intentionally separate from the evidence directory to avoid modifying the archive or current checkout.

Disposable Python environments, download caches, test state and browser binaries were removed after evidence capture. The small frozen archive, reports, logs, reproducers and screenshots remain. No working project virtual environment, user datasets or model state were deleted. Final cleanup details are recorded in cleanup-final.json.

Publication note: this report describes the frozen pre-publication source. The accompanying source changes and evidence were subsequently committed at the owner's request, with the seven findings still unresolved. Reproducer files retain their exact captured contents with `.py.txt` extensions; Python can execute these directly.
