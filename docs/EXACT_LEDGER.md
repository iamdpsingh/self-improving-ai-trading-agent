# Exact execution-ledger audit v1

The v0.4 SDK/CLI/API can independently audit operator-supplied executions using decimal monetary transport and exact rational FIFO cost basis. This closes an accounting capability gap; it does not convert existing exposure-weight paper sessions into actual executions. Full-project acceptance remains open, including the explicit paper-engine migration.

## Research workflow

```sh
uv sync --locked --python 3.12
uv run --locked trading-agent ledger-reconcile --file examples/ledger/request.json --ledger-policy examples/ledger/policy.json --principal researcher --root .local/ledger-audit
```

The same pure function is `reconcile_ledger(request, policy, principal, now=aware_utc_clock)` in the public package. Trusted callers inject the clock for deterministic tests. CLI/API use the real UTC clock. Request/policy schemas are in schemas/; examples are original synthetic fixtures with input and expected-output hashes. JSON monetary values are strings, never binary floating-point values; no exponent/NaN/Infinity or ambiguous numeric precision is accepted. Input decimal precision is bounded to 34 digits, 18 places and absolute 1e18. Derivative cash/quantity limits and 10,000-event bounds prevent runaway calculations; results above 8 MB reject. The CLI reader rejects duplicate JSON keys and inputs above 2 MB.

## Semantics and independent references

- Cash accounts have declared currency settlement scales 0–8. Each settlement/fee/dividend posting uses HALF_EVEN rounding once. FIFO lot basis remains rational internally and is exposed as integer numerator/denominator strings; partial fills and splits never dilute cost basis through repeated float rounding. Fees are expensed separately from trade P&L.
- Signed fills represent reported executions, not orders. Positive quantity buys and negative quantity sells. Shorts and negative cash each require explicit request flags. Those flags describe the audit scenario; they are not margin or execution permissions.
- Dividends require record_at, and use the admitted inventory at that record time. Payment effective_at can be later, so selling after record time does not erase entitlement. Equal timestamps follow event sequence, with entitlement immediately before the dividend. Record time outside the admitted tape history rejects. No withholding/tax calculation is inferred.
- Splits preserve aggregate basis and quantity-step constraints. An unsupported fractional/cash-in-lieu settlement rejects; a split invalidates a pre-split mark until an explicit post-split mark arrives.
- A fill does not invent a closing market mark. Net asset value is unavailable when a held instrument's mark or a required FX rate is missing/stale. Zero balances need no quote. Quotes specify base-currency units per one source-currency unit. Realized P&L, fees and income remain separated by currency; FX translation is a valuation, not fabricated FX trading profit.
- Event IDs bind immutable payload/availability metadata. Exact duplicate retries post once; conflicts, non-increasing unique sequence or backward effective time reject. Sequence gaps are allowed after authorization/cutoff filtering. Receipts and a chain hash reproduce accounting effects; their hashes establish consistency, not external truth or hostile-host authenticity.

## Authorization, provenance and local API configuration

The separate host policy restricts principal, source IDs and data rights before financial fields are parsed. Future capture rejects; records not eligible by effective/publication/capture cutoff are excluded. Source availability fields are operator assertions unless tied to a separately qualified provider capture receipt. Never backdate actual provider capture. A denied record contributes no lineage hash or financial aggregate.

For HTTP POST /v1/ledger/reconcile, the caller needs researcher/admin run permission AND the corresponding host-controlled policy under `<workspace>/ledger-policies/<role>.json`. For example, copy examples/ledger/policy.json to the private workspace's ledger-policies/researcher.json with mode 0600. Admin needs a separate admin policy with principal admin. Policies cannot come from the request. Symlinks and group/world-writable policies reject. Missing policy returns 503; invalid/denied calculations return a controlled redacted 400. Successful research responses remain private/no-store. Only input/policy/output hashes and cutoff are appended to the existing HMAC audit; supplied account/trade bodies are not logged.

There is no schema-v2 database migration: legacy model/paper state is preserved. Securely retain/export the source tape, policy version and result for reproducibility. Host policies and raw tapes are operator-managed and need their own private backup/retention controls; database restore cannot silently grant source entitlements. Protect any result files. No live provider key, brokerage account, routing or paid service is required.

## Supported scope and remaining work

This interface audits executions. It does not infer actual share trades from normalized strategy weights; assume neither that the old paper_orders table is a broker fill ledger nor that its scientific metrics are independent cash accounting. The separately versioned cash-only paper workflow below emits and reconciles canonical simulated fills. Broader financing, FX, corporate-action and persistent session behavior require separate qualification. Preserve old sessions and require explicit migration rather than rewriting their history. Options-specific exercise/assignment, tax and cash-in-lieu rules require separate contracts. Full provider/model/operating qualification remains open.

## Exact cash-only paper execution

```sh
uv run --locked python -m self_improving_trading_agent.paper_ledger --file examples/exact-paper/request.json --policy examples/exact-paper/policy.json --principal researcher
```

The new `exact-paper-v1` CLI and SDK replay an immutable, single-instrument, same-currency quote tape. Supply a private operator policy with independent order, quote and risk sources. Reject unknown rights before domain decoding. Events are processed in nondecreasing order of the latest of effective, publication and actual capture timestamps. A late observation cannot produce an earlier fill. Equal events with the same ID are idempotent and conflicts fail.

The policy sets starting cash, maximum position, maximum gross amount per fill, quote age, latency and fees. Pending market or limit orders receive partial fills from later eligible bid or ask liquidity in insertion order. Quotes have explicit marks and available sizes. The simulator never spends unavailable cash or borrows stock. An expired or stopped risk decision cancels pending orders when observed. A later approval does not resurrect them. Fees apply to the currency-rounded notional and each posting rounds half-even at the declared currency scale.

The output labels every fill as simulated and includes the normalized ledger request, a restricted ledger policy and the independent FIFO audit result. Publication and capture on derived ledger entries refer to parent observations, rather than implying an executed trade at the venue. Reconcile the ledger again with the existing ledger CLI or SDK and compare its output hash. The synthetic example ends with USD 808.59 cash, two units, USD 0.41 in fees and USD 1030.59 NAV. Restart by rerunning the same immutable request and policy.

The existing floating-point paper sessions keep their previous format. This separate mode does not import or rewrite their orders. Persistent live quote sessions, maker and queue models, FX, shorting, corporate actions, financing, and broader market qualification remain separate work. No gateway or order transmission is exposed.
