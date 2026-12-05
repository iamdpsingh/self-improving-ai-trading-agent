# Project 81 finite-data, resource and private-response boundaries

State: BOUNDED TASK VERIFIED on 2026-12-06; full project IN_PROGRESS. Base source: 93acc9539dfaa5a58c388e5b3cd6ed2b72685a84. User authorizes strengthening this full standalone fintech project; no pushes today.

Observed source gap: MarketBar admits positive infinity in every OHLCV field (with otherwise consistent bounds); PredictRequest admits infinite feature rows. Raw values can reach scientific transforms/persistence before a controlled finite-input error. API requests have no declared byte budget and authenticated financial responses lack explicit no-store headers. Existing downstream finite checks do not replace boundary validation.

Files: data.py, API request models/handlers/middleware, consistent numerical model config, pyproject/lock direct Starlette middleware requirement, regression tests and evidence/runbook. Keep valid request/response schemas and existing model/paper state intact; reject nonfinite/malformed/oversized inputs before computation. Pydantic errors must not echo private payloads or fail JSON serialization on Infinity. Model/framework financial quality is not certified by these fixes.

Acceptance: every MarketBar nonfinite numerical field and predicted feature value rejects; valid finite inputs still pass. Real FastAPI tests return controlled redacted 422, byte-budget 413 even without Content-Length, and private/no-store financial success/denial responses. SDK/CLI and full locked baseline suites, smoke, operations and package gates pass with evidence. Use declared 2 MB request budget; keep local loopback/host trust and no-live-execution scope. Exact source/commands and initial repro failures are retained. No remote writes.

Evidence: ../verification/2026-12-06-fintech-boundaries/REPORT.md. Exact source/commands and initial failures are retained. Local work remained unpushed throughout 2026-12-05; publication is eligible from 2026-12-06.
