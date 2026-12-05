# Project 81 — dashboard issue closure

Date: 2026-12-05 (Asia/Kolkata).

The three dashboard findings from the independent deep review are fixed:

1. Muted text and chart-label colors now use the existing readable secondary-text color. The previous 37-node low-contrast finding no longer reproduces in either sampled viewport.
2. All seven scrollable table wrappers have keyboard focus, distinct accessible region names and visible focus outlines. Real Tab navigation reaches every region; ArrowRight scrolls overflowing tables without a custom key handler.
3. Disconnect clears private model/experiment/session/portfolio/CV state, audit hashes/tooltips, telemetry, activity history, uploaded inputs and the model/rollback form fields, as well as the token. It aborts authenticated fetches and invalidates their session generation; delayed responses cannot repopulate previous-session panels. Switching tokens also clears private state. An old refresh cannot overwrite a new session's refresh results. Reconnect remains functional.

## Browser verification

Real Chromium checks use desktop 1440×1000/admin and mobile 390×844/viewer against an isolated loopback server. Tests assert zero axe WCAG A/AA violations in the sampled states, seven keyboard-reachable named regions, real horizontal arrow scrolling, cleared local credentials/form values/model data/telemetry/audit/activity, rejection of a deliberately delayed pre-disconnect model response, successful reconnect and no JavaScript runtime errors. See browser-results.json and the retained browser test/fixture. This is not a full manual WCAG or assistive-technology certification; Firefox/Safari are not claimed as tested.

Disconnect is a local client operation: it clears this page and its sessionStorage token. It does not revoke the API token or cancel work already accepted by the server. No server cookies or server-side logout sessions were introduced.

## Software verification

The complete Python 3.12 suite passes 70 tests with 91.21% coverage; Ruff lint and format checks pass. The backend's previous Python 3.12/3.13 verification remains separately recorded in ../2026-12-05-backend-fixes/REPORT.md. No unrelated backend behavior was changed.

## Modern Web Guidance

The responsive-table guide informed named focusable overflow regions; the accessibility guide informed :focus-visible outlines and real keyboard checks; the color guide informed normal-text contrast; and the privacy guide informed clearing private local data at the end of its purpose. Table semantics and native scrolling are preserved. No third-party browser/CDN script was added.

Disposable browser downloads and npm caches used for verification are removed after capture. The fixture uses synthetic model/token state and deletes it on exit. The report closes these three findings, not broader full-project acceptance.
