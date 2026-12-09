# Self-Improving AI Trading Agent — full-project requirements

Status: an in-progress v0.4 local release has verified software increments; broader full-project acceptance remains pending. These requirements are not a certification of completion. See the central 2026-12-05 defect-fix verification for exact tested sources and supported limits.

## Product capability


The standalone product must connect strategy discovery, explicit hypotheses, reproducible experiments, independent verification, selection/optimization, controlled adaptation, paper evaluation and monitored version/rollback workflows. Its improvement loop must generate and evaluate actual strategy/model changes against a fixed objective and reference baseline, with immutable experiment provenance and rejection of unqualified candidates.

Proposed acceptance includes causal/point-in-time inputs, training/validation/untouched evaluation splits, all selection trials, realistic transaction costs/latency/fills, multiple seeds and uncertainty, regime stress and model misspecification. Adaptive changes must pass independent risk/validation controls and remain observable/reversible. Test kill/rejection paths, holdout reuse, failed adaptations, restart/replay, provider outages and access/audit boundaries. Success is measured against predeclared criteria; neither autonomous research nor backtest gains prove future profitability.

Candidate reuse: 33–40 research capabilities, 67 experimentation, 59 independent risk, 48 paper trading and 65 incubation, with optional learned market-making/hedging strategies from 79/80 once built. These are planning candidates, not implemented integration claims. This product's research/adaptation loop is broader than a single quoting or options-hedging policy.

## Shared release acceptance


Each project needs its own supported product scope, usable end-to-end interfaces, installation and operation path, persistent state where applicable, documented contracts, examples and independent acceptance evidence. A library/CLI skeleton, canned demo, untrained model, thin orchestration wrapper, or the original components' bounded local v0.1 gates alone cannot establish full-project completion. Prototype milestones must remain explicitly partial.

Before calling a project complete, record the agreed product/release requirements and demonstrate every required capability. Include:

- Independently reproducible installation, pinned dependencies/configuration, usable user/admin and integration interfaces appropriate to the product, and end-to-end workflows using declared supported sources/models/tools. Record external service prerequisites and mock/synthetic limits.
- Versioned data/model/index/experiment state, migrations, idempotency/checkpoint/retry behavior, defined failure handling and tested recovery/backup/restore or rollback where applicable.
- Identity and resource permissions, secrets handling, isolation and least-privilege tool/data access, malicious input/prompt-injection handling, audit trails and model/provider/data licensing records.
- Independent functional, model-quality and adversarial evaluations, frozen versioned evaluation sets and baselines, explicit acceptance thresholds, regression suites, repeatable CI and real compatible integration tests. Passing software assertions alone is not an empirical-quality result.
- Measured latency/throughput/cost/resource limits under declared workloads, health/telemetry, failure and recovery drills, operational runbooks, release notes and a reproducible deployment path in an agreed test environment. Do not infer production readiness at an untested scale or topology.
- User/developer documentation, supported/deferred features, source/evidence-linked reports and the exact tested commit. Record the verified public repository URL and completion evidence centrally only when available.

A suitable user interface may be a web application, CLI, API/SDK, or combination selected from real user workflows. This scope update does not silently select a stack or authorize live trading, public service deployment, third-party messaging, production credentials or arbitrary external actions. Those remain separately scoped operational actions.

