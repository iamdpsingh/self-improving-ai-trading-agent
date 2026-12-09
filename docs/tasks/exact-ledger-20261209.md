# Independent financial ledger audit

User priority: complete standalone projects81–95 and their documentation before ArthaVenture. Operating scope: local releases using free public sources/free provider tiers; never require a paid service or publish credentials. Full release acceptance is not reduced to this task.

Base source:5730c2621a6e. Gap: paper/simulation reports use exposure fractions and scientific floating-point calculations; those reports do not establish exact cash/share/FIFO financial reconciliation. A weight trace alone does not identify actual fills. Implement an independently usable exact execution-audit contract instead of inventing fill prices/quantities from weights. Automatic paper-session conversion is a separate explicit migration.

Inputs: versioned execution/cash/mark/FX/split/dividend event tape, instrument ticks/lots, currency scales, explicit short/negative-cash permission, separate trusted source/principal/rights policy, as-of cutoff and deterministic test clock. Outputs: exact cash, rational FIFO lot basis and quantities, rounded realized/unrealized income/fee accounting, explicitly unavailable stale/missing valuation and replay hashes/receipts. No broker routing, margin approval or provider access.

Implementation: ledger.py public library; guarded API and CLI; schemas/examples; independent Fraction/hand-calculated tests. Atomicity is pure recomputation: failed tape returns no valid partial result; API persists only hash-bound audit metadata after a valid calculation. Keep existing paper state/backup/schema unchanged.

Acceptance: independent multi-fill/FIFO/short-close/fee/dividend/split/FX references; conflicting retries, invalid precision/ticks/lots, unauthorized and future records, stale/missing evidence, negative cash, malformed and over-budget input; exact retry hashes and decimal-context independence. API requires researcher/admin permission before invoking the ledger; CLI supports bounded strict JSON and redacted errors. Run full regressions/coverage, smoke/benchmark/recovery, package gates and documentation checks at actual source. Preserve failures; do not mark the whole project complete based on this increment.
