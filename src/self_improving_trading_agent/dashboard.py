"""Self-contained zero-CDN institutional Web Console UI for Project 81."""

from __future__ import annotations

__all__ = ["get_dashboard_html"]

_DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Project 81 — Self-Improving AI Trading Agent Console</title>
  <style>
    :root {
      --bg-base: #070b11;
      --bg-surface: #0d141f;
      --bg-elevated: #131d2c;
      --bg-input: #0a1019;
      --border-subtle: #1e2c40;
      --border-strong: #2d405c;
      --text-primary: #e6edf7;
      --text-secondary: #94a3b8;
      --text-muted: #94a3b8;
      --emerald: #10b981;
      --emerald-dim: rgba(16, 185, 129, 0.14);
      --amber: #f59e0b;
      --amber-dim: rgba(245, 158, 11, 0.14);
      --rose: #f43f5e;
      --rose-dim: rgba(244, 63, 94, 0.14);
      --sky: #38bdf8;
      --sky-dim: rgba(56, 189, 248, 0.14);
      --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      --font-mono: "SFMono-Regular", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --radius: 8px;
      --shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      background: radial-gradient(circle at top right, #101b2b 0%, var(--bg-base) 55%);
      color: var(--text-primary);
      font-family: var(--font-sans);
      font-size: 13px;
      line-height: 1.5;
      min-height: 100vh;
      -webkit-font-smoothing: antialiased;
    }

    .mono {
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums;
    }

    .num {
      font-variant-numeric: tabular-nums;
    }

    /* Top Header */
    .topbar {
      position: sticky;
      top: 0;
      z-index: 40;
      background: rgba(7, 11, 17, 0.92);
      backdrop-filter: blur(10px);
      border-bottom: 1px solid var(--border-subtle);
      padding: 12px 20px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }

    .brand-group {
      display: flex;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
    }

    .badge-81 {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      background: linear-gradient(135deg, #0f2922, #112236);
      border: 1px solid rgba(16, 185, 129, 0.35);
      color: #d1fae5;
      font-weight: 700;
      font-size: 12px;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      padding: 5px 10px;
      border-radius: 6px;
    }

    .badge-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--emerald);
      box-shadow: 0 0 8px var(--emerald);
    }

    .brand-title {
      font-size: 15px;
      font-weight: 600;
      color: var(--text-primary);
      letter-spacing: -0.01em;
    }

    .brand-sub {
      font-size: 11px;
      color: var(--amber);
      background: var(--amber-dim);
      border: 1px solid rgba(245, 158, 11, 0.3);
      padding: 2px 8px;
      border-radius: 999px;
      font-weight: 600;
      letter-spacing: 0.03em;
    }

    .status-strip {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }

    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
      border: 1px solid var(--border-strong);
      background: var(--bg-elevated);
      color: var(--text-secondary);
      white-space: nowrap;
    }

    .pill.ok {
      background: var(--emerald-dim);
      border-color: rgba(16, 185, 129, 0.4);
      color: #6ee7b7;
    }

    .pill.warn {
      background: var(--amber-dim);
      border-color: rgba(245, 158, 11, 0.4);
      color: #fcd34d;
    }

    .pill.err {
      background: var(--rose-dim);
      border-color: rgba(244, 63, 94, 0.45);
      color: #fda4af;
    }

    .pill.info {
      background: var(--sky-dim);
      border-color: rgba(56, 189, 248, 0.4);
      color: #7dd3fc;
    }

    .auth-bar {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }

    .auth-bar input {
      width: 220px;
      background: var(--bg-input);
      border: 1px solid var(--border-strong);
      color: var(--text-primary);
      padding: 6px 10px;
      border-radius: 6px;
      font-size: 12px;
      font-family: var(--font-mono);
    }

    .auth-bar input:focus,
    input:focus,
    select:focus,
    textarea:focus {
      outline: none;
      border-color: var(--emerald);
      box-shadow: 0 0 0 2px rgba(16, 185, 129, 0.18);
    }

    /* Buttons */
    button, .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      border: 1px solid var(--border-strong);
      background: var(--bg-elevated);
      color: var(--text-primary);
      font-family: var(--font-sans);
      font-size: 12px;
      font-weight: 600;
      padding: 6px 12px;
      border-radius: 6px;
      cursor: pointer;
      transition: background 0.15s ease, border-color 0.15s ease, opacity 0.15s ease;
    }

    button:hover:not(:disabled) {
      background: #1a283c;
      border-color: #3f587d;
    }

    button:disabled {
      opacity: 0.45;
      cursor: not-allowed;
    }

    button.primary {
      background: #065f46;
      border-color: #10b981;
      color: #ecfdf5;
    }

    button.primary:hover:not(:disabled) {
      background: #047857;
    }

    button.amber {
      background: #78350f;
      border-color: #f59e0b;
      color: #fef3c7;
    }

    button.amber:hover:not(:disabled) {
      background: #92400e;
    }

    button.danger {
      background: #7f1d1d;
      border-color: #f43f5e;
      color: #ffe4e6;
    }

    button.danger:hover:not(:disabled) {
      background: #991b1b;
    }

    button.sm {
      padding: 3px 8px;
      font-size: 11px;
    }

    /* Main Layout */
    .container {
      max-width: 1520px;
      margin: 0 auto;
      padding: 18px 20px 36px;
      display: grid;
      gap: 18px;
    }

    .banner {
      display: none;
      padding: 10px 14px;
      border-radius: var(--radius);
      border: 1px solid var(--border-strong);
      background: var(--bg-elevated);
      font-size: 12px;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }

    .banner.visible {
      display: flex;
    }

    .banner.error {
      background: var(--rose-dim);
      border-color: rgba(244, 63, 94, 0.45);
      color: #fecdd3;
    }

    .banner.success {
      background: var(--emerald-dim);
      border-color: rgba(16, 185, 129, 0.45);
      color: #a7f3d0;
    }

    .banner.warn {
      background: var(--amber-dim);
      border-color: rgba(245, 158, 11, 0.45);
      color: #fde68a;
    }

    .panel {
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      overflow: hidden;
    }

    .panel-header {
      padding: 12px 16px;
      border-bottom: 1px solid var(--border-subtle);
      background: rgba(19, 29, 44, 0.6);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: wrap;
    }

    .panel-title-wrap {
      display: flex;
      align-items: center;
      gap: 10px;
    }

    .panel-tag {
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--emerald);
      background: var(--emerald-dim);
      padding: 2px 6px;
      border-radius: 4px;
    }

    .panel-title {
      font-size: 14px;
      font-weight: 600;
      color: var(--text-primary);
    }

    .panel-body {
      padding: 16px;
      display: grid;
      gap: 16px;
    }

    .grid-2 {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
    }

    .grid-3 {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
    }

    .grid-4 {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }

    .grid-5 {
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 12px;
    }

    @media (max-width: 1100px) {
      .grid-2, .grid-3, .grid-4, .grid-5 {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
    }

    @media (max-width: 680px) {
      .grid-2, .grid-3, .grid-4, .grid-5 {
        grid-template-columns: 1fr;
      }
      .auth-bar input {
        width: 100%;
      }
    }

    .kpi-card {
      background: var(--bg-elevated);
      border: 1px solid var(--border-subtle);
      border-radius: 6px;
      padding: 12px 14px;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }

    .kpi-label {
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
      font-weight: 600;
    }

    .kpi-value {
      font-size: 20px;
      font-weight: 700;
      color: var(--text-primary);
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums;
      word-break: break-all;
    }

    .kpi-sub {
      font-size: 11px;
      color: var(--text-secondary);
    }

    .card-box {
      background: var(--bg-elevated);
      border: 1px solid var(--border-subtle);
      border-radius: 6px;
      padding: 14px;
      display: grid;
      gap: 12px;
    }

    .card-box h3 {
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-secondary);
      font-weight: 700;
    }

    /* Form Grid */
    .form-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 10px;
      align-items: end;
    }

    .field {
      display: flex;
      flex-direction: column;
      gap: 4px;
    }

    .field label {
      font-size: 11px;
      color: var(--text-secondary);
      font-weight: 600;
    }

    .field input,
    .field select,
    .field textarea {
      width: 100%;
      background: var(--bg-input);
      border: 1px solid var(--border-strong);
      color: var(--text-primary);
      padding: 6px 9px;
      border-radius: 6px;
      font-size: 12px;
      font-family: var(--font-sans);
    }

    .field textarea {
      font-family: var(--font-mono);
      min-height: 76px;
      resize: vertical;
    }

    /* Tables */
    .table-wrap {
      width: 100%;
      overflow-x: auto;
      border: 1px solid var(--border-subtle);
      border-radius: 6px;
      background: var(--bg-input);
    }

    .table-wrap:focus-visible {
      outline: 2px solid var(--sky);
      outline-offset: 3px;
    }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
      text-align: left;
    }

    th {
      background: #101927;
      color: var(--text-secondary);
      font-weight: 600;
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      padding: 8px 10px;
      border-bottom: 1px solid var(--border-subtle);
      white-space: nowrap;
    }

    td {
      padding: 7px 10px;
      border-bottom: 1px solid rgba(30, 44, 64, 0.65);
      color: var(--text-primary);
      white-space: nowrap;
      font-variant-numeric: tabular-nums;
    }

    tr:last-child td {
      border-bottom: none;
    }

    tbody tr:hover {
      background: rgba(255, 255, 255, 0.025);
    }

    td.wrap {
      white-space: normal;
      min-width: 180px;
      max-width: 360px;
    }

    .empty-row {
      text-align: center;
      color: var(--text-muted);
      padding: 18px 10px;
    }

    /* Charts */
    .chart-box {
      background: var(--bg-input);
      border: 1px solid var(--border-subtle);
      border-radius: 6px;
      padding: 12px;
      display: grid;
      gap: 8px;
    }

    .chart-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 11px;
      color: var(--text-secondary);
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }

    .chart-legend {
      display: flex;
      gap: 12px;
      font-size: 11px;
      text-transform: none;
      letter-spacing: 0;
    }

    .legend-item {
      display: inline-flex;
      align-items: center;
      gap: 5px;
    }

    .legend-swatch {
      width: 9px;
      height: 9px;
      border-radius: 2px;
    }

    svg.chart-svg {
      width: 100%;
      height: auto;
      display: block;
      overflow: visible;
    }

    /* Gauge */
    .gauge-wrap {
      display: flex;
      align-items: center;
      gap: 16px;
      flex-wrap: wrap;
    }

    .risk-metrics {
      display: grid;
      grid-template-columns: repeat(2, minmax(110px, 1fr));
      gap: 8px;
      flex: 1;
    }

    .mini-stat {
      background: var(--bg-input);
      border: 1px solid var(--border-subtle);
      border-radius: 5px;
      padding: 7px 10px;
    }

    .mini-stat .k {
      font-size: 10px;
      color: var(--text-muted);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }

    .mini-stat .v {
      font-size: 13px;
      font-weight: 700;
      font-family: var(--font-mono);
      margin-top: 2px;
    }

    .muted {
      color: var(--text-muted);
    }

    .text-ok { color: #6ee7b7; }
    .text-warn { color: #fcd34d; }
    .text-err { color: #fda4af; }
    .text-sky { color: #7dd3fc; }

    .row-actions {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }

    .hidden {
      display: none !important;
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand-group">
      <div class="badge-81">
        <span class="badge-dot" aria-hidden="true"></span>
        <span>Project 81</span>
      </div>
      <div>
        <div class="brand-title">Self-Improving AI Trading Agent</div>
      </div>
      <span class="brand-sub">SIMULATION &amp; PAPER ONLY · NO LIVE ROUTING</span>
    </div>

    <div class="status-strip">
      <span id="pill-health" class="pill warn">Health: checking...</span>
      <span id="pill-audit" class="pill">Audit HMAC: unverified</span>
      <span id="pill-role" class="pill">Role: unauthenticated</span>
    </div>

    <form id="auth-form" class="auth-bar" autocomplete="off">
      <input
        id="token-input"
        type="password"
        placeholder="Bearer token (memory / sessionStorage)"
        aria-label="Bearer token"
        spellcheck="false"
      />
      <select id="role-hint" aria-label="Role selector">
        <option value="auto">Role: Auto</option>
        <option value="admin">Role: Admin</option>
        <option value="researcher">Role: Researcher</option>
        <option value="viewer">Role: Viewer</option>
      </select>
      <button type="submit" class="primary">Connect</button>
      <button type="button" id="btn-clear-token">Disconnect</button>
      <button type="button" id="btn-refresh-all">Refresh All</button>
    </form>
  </header>

  <main class="container">
    <div id="alert-banner" class="banner" role="status" aria-live="polite">
      <span id="alert-text"></span>
      <button type="button" id="btn-dismiss-alert" class="sm">Dismiss</button>
    </div>

    <!-- 1. Active Deployment & Governance Panel -->
    <section id="section-governance" class="panel" aria-labelledby="title-governance">
      <div class="panel-header">
        <div class="panel-title-wrap">
          <span class="panel-tag">Governance</span>
          <h2 id="title-governance" class="panel-title">Active Deployment &amp; Model Registry</h2>
        </div>
        <div class="row-actions">
          <input
            id="rollback-reason"
            type="text"
            value="operator_rollback"
            placeholder="Rollback reason"
            aria-label="Rollback reason"
            style="background:var(--bg-input);border:1px solid var(--border-strong);color:var(--text-primary);padding:5px 9px;border-radius:6px;font-size:12px;"
          />
          <button type="button" id="btn-rollback" class="danger" disabled>
            Atomic Rollback
          </button>
        </div>
      </div>
      <div class="panel-body">
        <div class="grid-4">
          <div class="kpi-card">
            <span class="kpi-label">Active Model</span>
            <span id="active-model-id" class="kpi-value">—</span>
            <span id="active-model-version" class="kpi-sub">No active deployment</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">Activation Reason</span>
            <span id="active-model-reason" class="kpi-value" style="font-size:15px;">—</span>
            <span id="active-model-actor" class="kpi-sub">Actor: —</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">Activated At (UTC)</span>
            <span id="active-model-time" class="kpi-value" style="font-size:13px;">—</span>
            <span class="kpi-sub">Immutable deployment ledger</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">Registered Versions</span>
            <span id="model-count" class="kpi-value">0</span>
            <span id="model-role-note" class="kpi-sub">Admin role required for Promote/Rollback</span>
          </div>
        </div>

        <div class="table-wrap" tabindex="0" role="region" aria-label="Model registry">
          <table>
            <thead>
              <tr>
                <th>Model ID</th>
                <th>Version</th>
                <th>Framework</th>
                <th>Status</th>
                <th>Artifact SHA-256</th>
                <th>Created (UTC)</th>
                <th>Governance Action</th>
              </tr>
            </thead>
            <tbody id="models-tbody">
              <tr><td colspan="7" class="empty-row">Connect with a valid Bearer token to load the model registry.</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- 2. Self-Improvement Loop & Hypothesis Explorer -->
    <section id="section-loop" class="panel" aria-labelledby="title-loop">
      <div class="panel-header">
        <div class="panel-title-wrap">
          <span class="panel-tag">Research Loop</span>
          <h2 id="title-loop" class="panel-title">Self-Improvement Loop &amp; Hypothesis Explorer</h2>
        </div>
        <div class="row-actions">
          <select id="experiment-select" aria-label="Select stored experiment" style="background:var(--bg-input);border:1px solid var(--border-strong);color:var(--text-primary);padding:5px 9px;border-radius:6px;font-size:12px;">
            <option value="">Stored Experiments (0)</option>
          </select>
          <button type="button" id="btn-load-experiment">Load Experiment</button>
        </div>
      </div>
      <div class="panel-body">
        <form id="loop-form" class="card-box">
          <h3>Run New Improvement Experiment</h3>
          <div class="form-grid">
            <div class="field">
              <label for="exp-id">Experiment ID</label>
              <input id="exp-id" type="text" value="exp-console-1" required />
            </div>
            <div class="field">
              <label for="exp-source">Dataset Source</label>
              <select id="exp-source">
                <option value="synthetic">Synthetic Regime Generator</option>
                <option value="custom">Custom Dataset JSON</option>
              </select>
            </div>
            <div class="field">
              <label for="exp-regime">Synthetic Regime</label>
              <select id="exp-regime">
                <option value="predictable_momentum">predictable_momentum</option>
                <option value="mean_reverting">mean_reverting</option>
                <option value="random_walk">random_walk</option>
                <option value="crisis_shift">crisis_shift</option>
                <option value="volatility_clustering">volatility_clustering</option>
                <option value="flash_crash">flash_crash</option>
              </select>
            </div>
            <div class="field">
              <label for="exp-bars">Bar Count</label>
              <input id="exp-bars" type="number" min="90" max="2000" value="260" />
            </div>
            <div class="field">
              <label for="exp-seed">Seed</label>
              <input id="exp-seed" type="number" min="0" value="42" />
            </div>
            <div class="field">
              <label for="exp-rounds">Max Rounds</label>
              <select id="exp-rounds">
                <option value="1">1 (Base)</option>
                <option value="2" selected>2 (Iterative)</option>
                <option value="3">3 (Iterative)</option>
                <option value="4">4 (Deep)</option>
                <option value="5">5 (Deep)</option>
              </select>
            </div>
            <div class="field">
              <label for="exp-fver">Feature Version</label>
              <select id="exp-fver">
                <option value="v1">v1 (6 causal features)</option>
                <option value="v2" selected>v2 (14 causal features)</option>
              </select>
            </div>
            <div class="field">
              <label for="exp-min-imp">Min Sharpe Gain</label>
              <input id="exp-min-imp" type="number" step="0.01" min="0" value="0.05" />
            </div>
            <div class="field">
              <label for="exp-min-dsr">Min DSR</label>
              <input id="exp-min-dsr" type="number" step="0.05" min="0" max="1" value="0.50" />
            </div>
            <div class="field">
              <label for="exp-max-dd">Max Stress DD</label>
              <input id="exp-max-dd" type="number" step="0.01" min="0.02" max="0.95" value="0.25" />
            </div>
            <div class="field">
              <button type="submit" id="btn-run-loop" class="primary">Run Improvement Loop</button>
            </div>
          </div>
          <div id="custom-dataset-wrap" class="field hidden">
            <label for="exp-custom-json">Custom Dataset JSON ({"symbol": "...", "bars": [...]})</label>
            <textarea id="exp-custom-json" placeholder='{"symbol":"CUSTOM","bars":[...]}'></textarea>
          </div>
        </form>

        <div class="grid-5">
          <div class="kpi-card">
            <span class="kpi-label">Baseline Val Sharpe</span>
            <span id="exp-base-sharpe" class="kpi-value">—</span>
            <span id="exp-id-label" class="kpi-sub">No experiment loaded</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">Selected Candidate</span>
            <span id="exp-selected" class="kpi-value" style="font-size:15px;">—</span>
            <span id="exp-selected-ver" class="kpi-sub">Version: —</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">Untouched Holdout Sharpe</span>
            <span id="exp-holdout-sharpe" class="kpi-value">—</span>
            <span id="exp-holdout-dd" class="kpi-sub">Holdout DD: —</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">Statistical Gate</span>
            <span id="exp-acceptance" class="kpi-value" style="font-size:15px;">—</span>
            <span id="exp-rejection" class="kpi-sub">Rejection: —</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">Promotion Status</span>
            <span id="exp-promoted" class="kpi-value" style="font-size:15px;">—</span>
            <span class="kpi-sub">Role-enforced server authority</span>
          </div>
        </div>

        <div class="grid-2">
          <div class="chart-box">
            <div class="chart-header">
              <span>Candidate Validation Sharpe vs Baseline</span>
              <div class="chart-legend">
                <span class="legend-item"><span class="legend-swatch" style="background:var(--sky);"></span>Baseline</span>
                <span class="legend-item"><span class="legend-swatch" style="background:var(--emerald);"></span>Passed</span>
                <span class="legend-item"><span class="legend-swatch" style="background:var(--rose);"></span>Rejected</span>
              </div>
            </div>
            <div id="sharpe-chart-container"></div>
          </div>

          <div class="card-box">
            <h3>Hypotheses Provenance Log</h3>
            <div class="table-wrap" tabindex="0" role="region" aria-label="Research hypotheses" style="max-height: 240px; overflow-y: auto;">
              <table>
                <thead>
                  <tr>
                    <th>Round</th>
                    <th>Hypothesis</th>
                    <th>Model</th>
                    <th>Outcome</th>
                    <th>Rationale</th>
                  </tr>
                </thead>
                <tbody id="hypotheses-tbody">
                  <tr><td colspan="5" class="empty-row">No hypotheses recorded yet.</td></tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>

        <div class="table-wrap" tabindex="0" role="region" aria-label="Candidate trials">
          <table>
            <thead>
              <tr>
                <th>Candidate Model</th>
                <th>Framework</th>
                <th>Round</th>
                <th>Val Sharpe</th>
                <th>Δ vs Baseline</th>
                <th>DSR</th>
                <th>Purged CV Sharpe</th>
                <th>Stress Max DD</th>
                <th>Gate &amp; Status</th>
              </tr>
            </thead>
            <tbody id="trials-tbody">
              <tr><td colspan="9" class="empty-row">Run or load an experiment to inspect candidate trials.</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- 3. Paper Trading & RiskGuard Monitor -->
    <section id="section-paper" class="panel" aria-labelledby="title-paper">
      <div class="panel-header">
        <div class="panel-title-wrap">
          <span class="panel-tag">Paper &amp; Risk</span>
          <h2 id="title-paper" class="panel-title">Paper Trading &amp; RiskGuard Monitor</h2>
        </div>
        <div class="row-actions">
          <select id="paper-session-select" aria-label="Select paper session" style="background:var(--bg-input);border:1px solid var(--border-strong);color:var(--text-primary);padding:5px 9px;border-radius:6px;font-size:12px;">
            <option value="">Paper Sessions (0)</option>
          </select>
          <button type="button" id="btn-load-paper">Load Session</button>
        </div>
      </div>
      <div class="panel-body">
        <div class="grid-2">
          <form id="paper-create-form" class="card-box">
            <h3>Create Paper Trading Session</h3>
            <div class="form-grid">
              <div class="field">
                <label for="paper-sid">Session ID</label>
                <input id="paper-sid" type="text" value="paper-console-1" required />
              </div>
              <div class="field">
                <label for="paper-model">Model ID</label>
                <input id="paper-model" type="text" placeholder="e.g. ridge_alpha" required />
              </div>
              <div class="field">
                <label for="paper-ver">Version</label>
                <input id="paper-ver" type="number" min="1" value="1" required />
              </div>
              <div class="field">
                <label for="paper-cap">Initial Capital ($)</label>
                <input id="paper-cap" type="number" min="1000" step="1000" value="100000" />
              </div>
              <div class="field">
                <label for="paper-rb-dd">Auto-Rollback DD</label>
                <input id="paper-rb-dd" type="number" min="0.01" max="0.95" step="0.01" value="0.15" />
              </div>
              <div class="field">
                <label for="paper-max-lev">Max Leverage</label>
                <input id="paper-max-lev" type="number" min="0.1" max="5" step="0.1" value="1.0" />
              </div>
              <div class="field">
                <button type="submit" id="btn-create-paper" class="primary">Start Paper Session</button>
              </div>
            </div>
          </form>

          <div class="card-box">
            <h3>RiskGuard Circuit-Breaker &amp; Drawdown Gauge</h3>
            <div class="gauge-wrap">
              <div id="drawdown-gauge-container" style="width: 170px; flex-shrink: 0;"></div>
              <div class="risk-metrics">
                <div class="mini-stat">
                  <div class="k">Circuit Breaker</div>
                  <div id="rg-status" class="v text-ok">ARMED</div>
                </div>
                <div class="mini-stat">
                  <div class="k">Current Equity</div>
                  <div id="rg-equity" class="v">$100,000.00</div>
                </div>
                <div class="mini-stat">
                  <div class="k">Current Position</div>
                  <div id="rg-position" class="v">0.0000</div>
                </div>
                <div class="mini-stat">
                  <div class="k">Peak Drawdown</div>
                  <div id="rg-drawdown" class="v">0.00%</div>
                </div>
              </div>
            </div>
          </div>
        </div>

        <form id="paper-step-form" class="card-box">
          <h3>Step Market Bars (Idempotent Replay-Safe Execution)</h3>
          <div class="form-grid">
            <div class="field">
              <label for="step-mode">Bar Input Mode</label>
              <select id="step-mode">
                <option value="synthetic">Synthetic Next Bars</option>
                <option value="custom">Custom / Live Bars JSON</option>
              </select>
            </div>
            <div class="field">
              <label for="step-regime">Synthetic Regime</label>
              <select id="step-regime">
                <option value="predictable_momentum">predictable_momentum</option>
                <option value="mean_reverting">mean_reverting</option>
                <option value="crisis_shift">crisis_shift</option>
                <option value="flash_crash">flash_crash</option>
              </select>
            </div>
            <div class="field">
              <label for="step-count">Bars to Step</label>
              <input id="step-count" type="number" min="1" max="120" value="30" />
            </div>
            <div class="field">
              <button type="submit" id="btn-step-paper" class="amber">Step Paper Session</button>
            </div>
          </div>
          <div id="step-custom-wrap" class="field hidden">
            <label for="step-custom-json">Bars JSON Array ([{"timestamp": "...", "available_at": "...", "open": ..., "high": ..., "low": ..., "close": ..., "volume": ...}])</label>
            <textarea id="step-custom-json" placeholder='[{"timestamp":"2026-01-01T16:00:00Z","available_at":"2026-01-01T16:00:00Z","open":100,"high":101,"low":99,"close":100.5,"volume":12000}]'></textarea>
          </div>
        </form>

        <div class="grid-2">
          <div class="chart-box">
            <div class="chart-header">
              <span>Paper Equity Curve</span>
              <span id="equity-chart-meta" class="muted">0 fills</span>
            </div>
            <div id="equity-chart-container"></div>
          </div>
          <div class="chart-box">
            <div class="chart-header">
              <span>Underwater Drawdown Curve</span>
              <span id="dd-chart-meta" class="muted">Peak-to-trough</span>
            </div>
            <div id="drawdown-chart-container"></div>
          </div>
        </div>

        <div class="table-wrap" tabindex="0" role="region" aria-label="Paper orders" style="max-height: 280px; overflow-y: auto;">
          <table>
            <thead>
              <tr>
                <th>Order #</th>
                <th>Bar Timestamp</th>
                <th>Signal</th>
                <th>Target Pos</th>
                <th>Filled Pos</th>
                <th>Fill Cost</th>
                <th>Step PnL</th>
                <th>Equity</th>
                <th>Drawdown</th>
                <th>Risk Event</th>
              </tr>
            </thead>
            <tbody id="orders-tbody">
              <tr><td colspan="10" class="empty-row">Create or select a paper trading session to inspect fills and risk events.</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- 4. System Telemetry & Audit Trail -->
    <section id="section-telemetry" class="panel" aria-labelledby="title-telemetry">
      <div class="panel-header">
        <div class="panel-title-wrap">
          <span class="panel-tag">Observability</span>
          <h2 id="title-telemetry" class="panel-title">System Telemetry &amp; HMAC Audit Trail</h2>
        </div>
        <button type="button" id="btn-verify-audit" class="sm">Verify Audit Chain</button>
      </div>
      <div class="panel-body">
        <div class="grid-5">
          <div class="kpi-card">
            <span class="kpi-label">Total API Requests</span>
            <span id="tel-requests" class="kpi-value">0</span>
            <span class="kpi-sub">Instrumented /v1/* traffic</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">API p50 Latency</span>
            <span id="tel-p50" class="kpi-value">0.0 ms</span>
            <span class="kpi-sub">Median response time</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">API p95 Latency</span>
            <span id="tel-p95" class="kpi-value">0.0 ms</span>
            <span class="kpi-sub">Tail latency budget</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">Audit Events</span>
            <span id="tel-audit-count" class="kpi-value">0</span>
            <span id="tel-audit-status" class="kpi-sub">Chain status: —</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">Head HMAC-SHA256</span>
            <span id="tel-head-hmac" class="kpi-value" style="font-size:12px;">—</span>
            <span class="kpi-sub">Tamper-evident ledger tip</span>
          </div>
        </div>

        <div class="grid-2">
          <div class="card-box">
            <h3>Endpoint Telemetry Breakdown</h3>
            <div class="table-wrap" tabindex="0" role="region" aria-label="Endpoint telemetry" style="max-height: 220px; overflow-y: auto;">
              <table>
                <thead>
                  <tr>
                    <th>Endpoint</th>
                    <th>Calls</th>
                    <th>p50 (ms)</th>
                    <th>p95 (ms)</th>
                    <th>Errors</th>
                  </tr>
                </thead>
                <tbody id="telemetry-endpoints-tbody">
                  <tr><td colspan="5" class="empty-row">No endpoint telemetry recorded yet.</td></tr>
                </tbody>
              </table>
            </div>
          </div>

          <div class="card-box">
            <h3>Console Session Activity Log</h3>
            <div class="table-wrap" tabindex="0" role="region" aria-label="Console activity" style="max-height: 220px; overflow-y: auto;">
              <table>
                <thead>
                  <tr>
                    <th>Time (UTC)</th>
                    <th>Operation</th>
                    <th>Status</th>
                    <th>Detail</th>
                  </tr>
                </thead>
                <tbody id="console-log-tbody">
                  <tr><td colspan="4" class="empty-row">Console initialized.</td></tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- 5. Multi-Asset Portfolio, CPCV & Walk-Forward Analysis -->
    <section id="section-portfolio" class="panel" aria-labelledby="title-portfolio">
      <div class="panel-header">
        <div class="panel-title-wrap">
          <span class="panel-tag">Portfolio &amp; CV</span>
          <h2 id="title-portfolio" class="panel-title">Multi-Asset Portfolio, CPCV &amp; Walk-Forward Analysis</h2>
        </div>
        <div class="row-actions">
          <span id="port-pbo-badge" class="pill">PBO: —</span>
        </div>
      </div>
      <div class="panel-body">
        <div class="grid-2">
          <form id="portfolio-form" class="card-box">
            <h3>Multi-Asset Portfolio Optimization</h3>
            <div class="form-grid">
              <div class="field">
                <label for="port-assets">Universe Assets</label>
                <select id="port-assets">
                  <option value="3">3 Assets</option>
                  <option value="4" selected>4 Assets</option>
                  <option value="5">5 Assets</option>
                  <option value="6">6 Assets</option>
                </select>
              </div>
              <div class="field">
                <label for="port-bars">Bar Count</label>
                <input id="port-bars" type="number" min="60" max="1000" value="160" />
              </div>
              <div class="field">
                <label for="port-lookback">Cov Lookback</label>
                <input id="port-lookback" type="number" min="10" max="200" value="40" />
              </div>
              <div class="field">
                <label for="port-max-lev">Max Leverage</label>
                <input id="port-max-lev" type="number" step="0.1" min="0.2" max="5.0" value="1.0" />
              </div>
              <div class="field">
                <label for="port-max-wt">Max Asset Weight</label>
                <input id="port-max-wt" type="number" step="0.05" min="0.1" max="1.0" value="0.35" />
              </div>
              <div class="field">
                <label for="port-neutral">Market Neutral</label>
                <select id="port-neutral">
                  <option value="true" selected>True (Dollar Neutral)</option>
                  <option value="false">False (Directional)</option>
                </select>
              </div>
              <div class="field">
                <label for="port-seed">Seed</label>
                <input id="port-seed" type="number" min="0" value="42" />
              </div>
              <div class="field">
                <button type="submit" id="btn-run-portfolio" class="primary">Run Portfolio Opt</button>
              </div>
            </div>
          </form>

          <form id="cv-form" class="card-box">
            <h3>CPCV / PBO &amp; Walk-Forward Check</h3>
            <div class="form-grid">
              <div class="field">
                <label for="cv-regime">Regime</label>
                <select id="cv-regime">
                  <option value="predictable_momentum">predictable_momentum</option>
                  <option value="mean_reverting">mean_reverting</option>
                  <option value="random_walk">random_walk</option>
                  <option value="crisis_shift">crisis_shift</option>
                  <option value="volatility_clustering">volatility_clustering</option>
                  <option value="flash_crash">flash_crash</option>
                </select>
              </div>
              <div class="field">
                <label for="cv-bars">Bar Count</label>
                <input id="cv-bars" type="number" min="120" max="1000" value="220" />
              </div>
              <div class="field">
                <label for="cv-splits">CPCV Splits (N)</label>
                <select id="cv-splits">
                  <option value="4">4</option>
                  <option value="6" selected>6</option>
                  <option value="8">8</option>
                </select>
              </div>
              <div class="field">
                <label for="cv-test-groups">Test Groups (k)</label>
                <select id="cv-test-groups">
                  <option value="1">1</option>
                  <option value="2" selected>2</option>
                  <option value="3">3</option>
                </select>
              </div>
              <div class="field">
                <label for="cv-train-win">WF Train Window</label>
                <input id="cv-train-win" type="number" min="30" max="500" value="80" />
              </div>
              <div class="field">
                <label for="cv-test-win">WF Test Window</label>
                <input id="cv-test-win" type="number" min="10" max="200" value="20" />
              </div>
              <div class="field">
                <label for="cv-model-kind">WF Model</label>
                <select id="cv-model-kind">
                  <option value="ridge_alpha" selected>ridge_alpha</option>
                  <option value="elastic_net">elastic_net</option>
                  <option value="hist_gbm">hist_gbm</option>
                  <option value="pytorch_mlp">pytorch_mlp</option>
                </select>
              </div>
              <div class="field">
                <button type="submit" id="btn-run-cv" class="amber">Run CPCV &amp; Walk-Forward</button>
              </div>
            </div>
          </form>
        </div>

        <div class="grid-5">
          <div class="kpi-card">
            <span class="kpi-label">Portfolio Sharpe</span>
            <span id="port-sharpe" class="kpi-value">—</span>
            <span id="port-ret" class="kpi-sub">Total Return: —</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">Avg Turnover</span>
            <span id="port-turnover" class="kpi-value">—</span>
            <span id="port-dd" class="kpi-sub">Max DD: —</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">Net Exposure</span>
            <span id="port-net-exp" class="kpi-value">—</span>
            <span id="port-gross-lev" class="kpi-sub">Gross Leverage: —</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">CPCV PBO</span>
            <span id="cv-pbo" class="kpi-value">—</span>
            <span id="cv-mean-oos" class="kpi-sub">Mean OOS Sharpe: —</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">Stitched WF Sharpe</span>
            <span id="wf-sharpe" class="kpi-value">—</span>
            <span id="wf-degrad" class="kpi-sub">Degradation: —</span>
          </div>
        </div>

        <div class="grid-2">
          <div class="chart-box">
            <div class="chart-header">
              <span>Final Portfolio Asset Weights</span>
              <div class="chart-legend">
                <span class="legend-item"><span class="legend-swatch" style="background:var(--emerald);"></span>Long</span>
                <span class="legend-item"><span class="legend-swatch" style="background:var(--rose);"></span>Short</span>
              </div>
            </div>
            <div id="portfolio-weights-chart-container"></div>
          </div>

          <div class="chart-box">
            <div class="chart-header">
              <span>Portfolio Equity Curve</span>
              <span id="portfolio-equity-meta" class="muted">0 steps</span>
            </div>
            <div id="portfolio-equity-chart-container"></div>
          </div>
        </div>

        <div class="table-wrap" tabindex="0" role="region" aria-label="Walk-forward windows" style="max-height: 220px; overflow-y: auto;">
          <table>
            <thead>
              <tr>
                <th>WF Window #</th>
                <th>Window Sharpe</th>
                <th>OOS Status</th>
              </tr>
            </thead>
            <tbody id="wf-windows-tbody">
              <tr><td colspan="3" class="empty-row">Run CPCV &amp; Walk-Forward check to inspect rolling out-of-sample windows.</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </section>
  </main>

  <script>
    (function () {
      "use strict";

      const TOKEN_KEY = "sita_bearer_token";
      const SVG_NS = "http://www.w3.org/2000/svg";

      let authEpoch = 0;
      let authRequests = new AbortController();

      const state = {
        token: "",
        roleHint: "auto",
        detectedRole: "unauthenticated",
        models: [],
        activeDeployment: null,
        experiments: [],
        currentExperiment: null,
        hypotheses: [],
        paperSessions: [],
        currentSession: null,
        currentOrders: [],
        health: null,
        audit: null,
        telemetry: null,
        portfolioResult: null,
        cpcvResult: null,
        walkForwardResult: null,
        activityLog: [],
      };

      function clearPrivateState() {
        authEpoch += 1;
        authRequests.abort();
        authRequests = new AbortController();
        state.models = [];
        state.activeDeployment = null;
        state.experiments = [];
        state.currentExperiment = null;
        state.hypotheses = [];
        state.paperSessions = [];
        state.currentSession = null;
        state.currentOrders = [];
        state.audit = null;
        state.telemetry = null;
        state.portfolioResult = null;
        state.cpcvResult = null;
        state.walkForwardResult = null;
        state.activityLog = [];
        document.querySelectorAll("main form").forEach(function (form) { form.reset(); });
        document.getElementById("paper-model").value = "";
        document.getElementById("rollback-reason").value = document.getElementById("rollback-reason").defaultValue;
        document.getElementById("custom-dataset-wrap").classList.add("hidden");
        document.getElementById("step-custom-wrap").classList.add("hidden");
        renderModels();
        renderExperiment();
        renderHypotheses();
        renderPaperSession();
        renderAudit();
        renderTelemetry();
        renderPortfolioAndCv();
        renderActivityLog();
        populateSelectors();
      }

      function escapeHtml(value) {
        return String(value ?? "")
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;")
          .replace(/'/g, "&#39;");
      }

      function el(tag, attrs, children) {
        const node = document.createElement(tag);
        if (attrs) {
          Object.keys(attrs).forEach(function (k) {
            const v = attrs[k];
            if (v === null || v === undefined) return;
            if (k === "class") {
              node.className = v;
            } else if (k === "text") {
              node.textContent = String(v);
            } else if (k === "disabled") {
              node.disabled = Boolean(v);
            } else if (k.startsWith("on") && typeof v === "function") {
              node.addEventListener(k.slice(2).toLowerCase(), v);
            } else {
              node.setAttribute(k, String(v));
            }
          });
        }
        if (children !== undefined && children !== null) {
          const list = Array.isArray(children) ? children : [children];
          list.forEach(function (child) {
            if (child === null || child === undefined) return;
            if (typeof child === "string" || typeof child === "number") {
              node.appendChild(document.createTextNode(String(child)));
            } else {
              node.appendChild(child);
            }
          });
        }
        return node;
      }

      function svgEl(tag, attrs, children) {
        const node = document.createElementNS(SVG_NS, tag);
        if (attrs) {
          Object.keys(attrs).forEach(function (k) {
            if (attrs[k] !== null && attrs[k] !== undefined) {
              node.setAttribute(k, String(attrs[k]));
            }
          });
        }
        if (children) {
          const list = Array.isArray(children) ? children : [children];
          list.forEach(function (c) {
            if (c) node.appendChild(c);
          });
        }
        return node;
      }

      function clearNode(node) {
        while (node.firstChild) {
          node.removeChild(node.firstChild);
        }
      }

      function fmtNum(val, digits) {
        if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
        return Number(val).toFixed(digits === undefined ? 3 : digits);
      }

      function fmtPct(val, digits) {
        if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
        return (Number(val) * 100).toFixed(digits === undefined ? 2 : digits) + "%";
      }

      function fmtMoney(val) {
        if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
        return "$" + Number(val).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
      }

      function shortHash(val) {
        if (!val) return "—";
        const s = String(val);
        return s.length > 16 ? s.slice(0, 10) + "..." + s.slice(-6) : s;
      }

      function showBanner(msg, kind) {
        const banner = document.getElementById("alert-banner");
        const text = document.getElementById("alert-text");
        banner.className = "banner visible " + (kind || "warn");
        text.textContent = String(msg);
      }

      function hideBanner() {
        document.getElementById("alert-banner").className = "banner";
      }

      function logActivity(op, status, detail) {
        const now = new Date().toISOString().replace(/\.\d+Z$/, "Z");
        state.activityLog.unshift({ time: now, op: op, status: status, detail: detail });
        if (state.activityLog.length > 40) state.activityLog.pop();
        renderActivityLog();
      }

      function getEffectiveRole() {
        if (!state.token) return "unauthenticated";
        if (state.roleHint && state.roleHint !== "auto") return state.roleHint;
        return state.detectedRole;
      }

      function updateRoleUI() {
        const role = getEffectiveRole();
        const pill = document.getElementById("pill-role");
        const label = role.charAt(0).toUpperCase() + role.slice(1);
        pill.textContent = "Role: " + label;
        if (role === "admin") {
          pill.className = "pill ok";
        } else if (role === "researcher") {
          pill.className = "pill info";
        } else if (role === "viewer") {
          pill.className = "pill warn";
        } else {
          pill.className = "pill";
        }

        const canAdminAct = role === "admin" || (role === "authenticated" && state.roleHint === "auto");
        const canRun = role === "admin" || role === "researcher" || role === "authenticated";
        document.getElementById("btn-rollback").disabled = !state.token || !canAdminAct;
        document.getElementById("btn-run-loop").disabled = !state.token || !canRun;
        document.getElementById("btn-create-paper").disabled = !state.token || !canRun;
        document.getElementById("btn-step-paper").disabled = !state.token || !canRun;
        document.getElementById("btn-run-portfolio").disabled = !state.token || !canRun;
        document.getElementById("btn-run-cv").disabled = !state.token || !canRun;
        if (!state.token) {
          document.getElementById("model-role-note").textContent = "Connect with a Bearer token to manage models";
        } else if (role === "viewer") {
          document.getElementById("model-role-note").textContent = "Viewer role: read-only mode (Promote/Rollback locked)";
        } else if (role === "researcher") {
          document.getElementById("model-role-note").textContent = "Researcher role: can run experiments & paper, Promote/Rollback locked";
        } else if (role === "admin") {
          document.getElementById("model-role-note").textContent = "Admin authority active";
        } else {
          document.getElementById("model-role-note").textContent = "Server RBAC enforces Admin role on Promote/Rollback";
        }
        renderModels();
      }

      async function apiFetch(path, options) {
        const epoch = authEpoch;
        const opts = Object.assign({}, options || {});
        if (path !== "/health") opts.signal = authRequests.signal;
        const headers = Object.assign({}, opts.headers || {});
        if (state.token && path !== "/health") {
          headers["Authorization"] = "Bearer " + state.token;
        }
        if (opts.body && !headers["Content-Type"]) {
          headers["Content-Type"] = "application/json";
        }
        opts.headers = headers;

        const resp = await fetch(path, opts);
        let payload = null;
        const ctype = resp.headers.get("content-type") || "";
        if (ctype.indexOf("application/json") !== -1) {
          payload = await resp.json();
        } else {
          payload = await resp.text();
        }

        if (epoch !== authEpoch) throw new DOMException("Session changed", "AbortError");

        if (resp.status === 401) {
          state.detectedRole = "unauthenticated";
          updateRoleUI();
        } else if (resp.status === 403) {
          const detail = payload && payload.detail ? String(payload.detail) : "";
          if (detail.indexOf("'viewer'") !== -1) state.detectedRole = "viewer";
          else if (detail.indexOf("'researcher'") !== -1) state.detectedRole = "researcher";
          updateRoleUI();
        } else if (resp.ok && state.token) {
          if (path === "/v1/promote" || path === "/v1/rollback") {
            state.detectedRole = "admin";
          } else if (
            path === "/v1/loop/run" ||
            (path.indexOf("/v1/paper/sessions") !== -1 && opts.method === "POST") ||
            path === "/v1/portfolio/evaluate" ||
            path === "/v1/cv/cpcv" ||
            path === "/v1/cv/walk-forward"
          ) {
            if (state.detectedRole !== "admin") state.detectedRole = "researcher";
          } else if (state.detectedRole === "unauthenticated") {
            state.detectedRole = "authenticated";
          }
          updateRoleUI();
        }

        if (!resp.ok) {
          const errMsg = (payload && payload.detail) ? payload.detail : ("HTTP " + resp.status);
          logActivity((opts.method || "GET") + " " + path, "HTTP " + resp.status, errMsg);
          throw new Error(errMsg);
        }
        logActivity((opts.method || "GET") + " " + path, "OK (" + resp.status + ")", "Success");
        return payload;
      }

      // Deterministic PRNG + synthetic MarketBar generator matching Project 81 MarketBar bounds
      function makeRng(seed) {
        let s = (Number(seed) || 42) >>> 0;
        return function () {
          s = (s + 0x6D2B79F5) | 0;
          let t = Math.imul(s ^ (s >>> 15), 1 | s);
          t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
          return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
        };
      }

      function randNormal(rng) {
        const u1 = Math.max(1e-12, rng());
        const u2 = rng();
        return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
      }

      function generateSyntheticBars(regime, count, seed, startDate, startPrice) {
        const rng = makeRng(seed);
        let price = startPrice || 100.0;
        let prevRet = 0.0;
        let condVol = 0.01;
        const baseTime = startDate ? new Date(startDate).getTime() : Date.UTC(2025, 0, 1, 16, 0, 0);
        const bars = [];
        for (let i = 0; i < count; i++) {
          let ret = 0.0;
          if (regime === "predictable_momentum") {
            ret = 0.55 * prevRet + 0.0008 + randNormal(rng) * 0.004;
          } else if (regime === "mean_reverting") {
            ret = -0.45 * prevRet + randNormal(rng) * 0.006;
          } else if (regime === "crisis_shift") {
            const vol = i >= Math.floor(count / 2) ? 0.035 : 0.006;
            const drift = i >= Math.floor(count / 2) ? -0.004 : 0.001;
            ret = drift + randNormal(rng) * vol;
          } else if (regime === "volatility_clustering") {
            condVol = Math.min(0.06, Math.max(0.004, 0.85 * condVol + 0.15 * Math.abs(prevRet)));
            ret = randNormal(rng) * condVol;
          } else if (regime === "flash_crash") {
            if (i === Math.floor(count * 0.65)) ret = -0.14;
            else if (i === Math.floor(count * 0.65) + 1) ret = 0.05;
            else ret = 0.0003 + randNormal(rng) * 0.007;
          } else {
            ret = randNormal(rng) * 0.012;
          }
          ret = Math.max(-0.25, Math.min(0.25, ret));
          const openP = price;
          const closeP = Math.max(1.0, openP * (1.0 + ret));
          const highP = Math.max(openP, closeP) * (1.0 + Math.abs(randNormal(rng) * 0.002));
          const lowP = Math.min(openP, closeP) * (1.0 - Math.abs(randNormal(rng) * 0.002));
          const ts = new Date(baseTime + i * 86400 * 1000).toISOString().replace(/\.\d+Z$/, "Z");
          bars.push({
            timestamp: ts,
            available_at: ts,
            open: Number(openP.toFixed(6)),
            high: Number(highP.toFixed(6)),
            low: Number(lowP.toFixed(6)),
            close: Number(closeP.toFixed(6)),
            volume: Number((10000 + Math.floor(Math.abs(ret) * 1000000)).toFixed(2)),
          });
          price = closeP;
          prevRet = ret;
        }
        return bars;
      }

      // Renderers (safe DOM APIs using createElement, textContent, and createElementNS)
      function renderHealth() {
        const pill = document.getElementById("pill-health");
        if (!state.health) {
          pill.className = "pill err";
          pill.textContent = "Health: unreachable";
          return;
        }
        const ok = state.health.status === "ok";
        pill.className = ok ? "pill ok" : "pill err";
        pill.textContent = "Health: " + (state.health.status || "unknown") + " (v" + (state.health.version || "?") + ")";
      }

      function renderAudit() {
        const pill = document.getElementById("pill-audit");
        const countEl = document.getElementById("tel-audit-count");
        const statusEl = document.getElementById("tel-audit-status");
        const hmacEl = document.getElementById("tel-head-hmac");
        if (!state.audit) {
          pill.className = "pill";
          pill.textContent = "Audit HMAC: unverified";
          countEl.textContent = "—";
          statusEl.textContent = "Connect to verify audit history";
          statusEl.className = "kpi-sub";
          hmacEl.textContent = "—";
          hmacEl.removeAttribute("title");
          return;
        }
        const valid = Boolean(state.audit.valid);
        const count = state.audit.count ?? 0;
        pill.className = valid ? "pill ok" : "pill err";
        pill.textContent = valid ? ("Audit HMAC: VALID (" + count + ")") : "Audit HMAC: BROKEN";
        countEl.textContent = String(count);
        statusEl.textContent = valid ? "Chain integrity verified" : ("Broken at seq " + (state.audit.broken_seq ?? "?"));
        statusEl.className = "kpi-sub " + (valid ? "text-ok" : "text-err");
        hmacEl.textContent = shortHash(state.audit.head_hmac);
        hmacEl.title = String(state.audit.head_hmac || "");
      }

      function statusBadge(status) {
        const s = String(status || "unknown").toLowerCase();
        let cls = "pill";
        if (s === "active" || s === "promoted" || s === "passed" || s === "valid" || s === "ok") cls += " ok";
        else if (s === "validated" || s === "paused" || s === "warning") cls += " warn";
        else if (s === "rejected" || s === "halted" || s === "killed" || s === "failed") cls += " err";
        else cls += " info";
        return el("span", { class: cls, text: status });
      }

      function renderModels() {
        const active = state.activeDeployment;
        document.getElementById("active-model-id").textContent = active ? active.model_id : "—";
        document.getElementById("active-model-version").textContent = active ? ("Version v" + active.version) : "No active deployment";
        document.getElementById("active-model-reason").textContent = active ? active.reason : "—";
        document.getElementById("active-model-actor").textContent = active ? ("Actor: " + active.actor) : "Actor: —";
        document.getElementById("active-model-time").textContent = active ? active.activated_at : "—";
        document.getElementById("model-count").textContent = String(state.models.length);

        const tbody = document.getElementById("models-tbody");
        clearNode(tbody);
        if (!state.models.length) {
          tbody.appendChild(el("tr", null, el("td", { colspan: 7, class: "empty-row", text: state.token ? "No models registered yet. Run an improvement experiment." : "Connect with a valid Bearer token to load the model registry." })));
          return;
        }
        const role = getEffectiveRole();
        const canAdminAct = role === "admin" || (role === "authenticated" && state.roleHint === "auto");
        state.models.forEach(function (m) {
          const isActive = active && active.model_id === m.model_id && Number(active.version) === Number(m.version);
          const canPromote = Boolean(state.token) && canAdminAct && m.status !== "rejected" && !isActive;
          const btn = el("button", {
            type: "button",
            class: canPromote ? "primary sm" : "sm",
            disabled: !canPromote,
            text: isActive ? "Active" : "Promote",
            onClick: function () { handlePromote(m.model_id, m.version); },
          });
          const row = el("tr", null, [
            el("td", { class: "mono", text: m.model_id }),
            el("td", { class: "mono", text: "v" + m.version }),
            el("td", { class: "mono", text: m.framework }),
            el("td", null, statusBadge(m.status)),
            el("td", { class: "mono", title: m.artifact_sha256, text: shortHash(m.artifact_sha256) }),
            el("td", { class: "mono", text: m.created_at }),
            el("td", null, btn),
          ]);
          tbody.appendChild(row);
        });
      }

      function renderSharpeChart(exp) {
        const container = document.getElementById("sharpe-chart-container");
        clearNode(container);
        if (!exp || !Array.isArray(exp.trials) || !exp.trials.length) {
          container.appendChild(el("div", { class: "empty-row", text: "No trial data available for chart." }));
          return;
        }

        const baseVal = exp.baseline_val ? Number(exp.baseline_val.sharpe || 0) : 0;
        const items = [{ label: "baseline", sharpe: baseVal, kind: "base" }];
        exp.trials.forEach(function (t) {
          const vm = t.val_metrics || {};
          items.push({
            label: (t.model_id || "cand") + (t.round_num ? (" r" + t.round_num) : ""),
            sharpe: Number(vm.sharpe || 0),
            kind: t.validation_passed ? "pass" : "fail",
          });
        });

        const W = 620;
        const H = 220;
        const padL = 48;
        const padR = 16;
        const padT = 18;
        const padB = 46;
        const plotW = W - padL - padR;
        const plotH = H - padT - padB;

        const vals = items.map(function (i) { return i.sharpe; }).concat([0]);
        let minV = Math.min.apply(null, vals);
        let maxV = Math.max.apply(null, vals);
        if (Math.abs(maxV - minV) < 0.2) {
          maxV += 0.2;
          minV -= 0.2;
        } else {
          const margin = (maxV - minV) * 0.15;
          maxV += margin;
          minV = Math.min(0, minV - margin * 0.3);
        }

        function yOf(v) {
          return padT + ((maxV - v) / (maxV - minV)) * plotH;
        }

        const svg = svgEl("svg", { class: "chart-svg", viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Candidate Sharpe comparison bar chart" });
        const yZero = yOf(0);
        const yBase = yOf(baseVal);

        // Grid ticks
        for (let g = 0; g <= 4; g++) {
          const v = minV + ((maxV - minV) * g) / 4;
          const y = yOf(v);
          svg.appendChild(svgEl("line", { x1: padL, y1: y, x2: W - padR, y2: y, stroke: "#1e2c40", "stroke-width": 1 }));
          const lbl = svgEl("text", { x: padL - 6, y: y + 3, fill: "#94a3b8", "font-size": 10, "text-anchor": "end", "font-family": "monospace" });
          lbl.textContent = v.toFixed(2);
          svg.appendChild(lbl);
        }

        // Baseline reference line
        svg.appendChild(svgEl("line", { x1: padL, y1: yBase, x2: W - padR, y2: yBase, stroke: "#38bdf8", "stroke-width": 1.2, "stroke-dasharray": "4,4" }));

        const slotW = plotW / items.length;
        const barW = Math.min(46, Math.max(12, slotW * 0.62));
        items.forEach(function (item, idx) {
          const cx = padL + slotW * (idx + 0.5);
          const x = cx - barW / 2;
          const yVal = yOf(item.sharpe);
          const yTop = Math.min(yZero, yVal);
          const h = Math.max(2, Math.abs(yVal - yZero));
          const fill = item.kind === "base" ? "#38bdf8" : (item.kind === "pass" ? "#10b981" : "#f43f5e");
          svg.appendChild(svgEl("rect", { x: x, y: yTop, width: barW, height: h, rx: 3, fill: fill, opacity: "0.9" }));

          const vTxt = svgEl("text", { x: cx, y: yTop - 4, fill: "#e6edf7", "font-size": 9.5, "text-anchor": "middle", "font-family": "monospace" });
          vTxt.textContent = item.sharpe.toFixed(2);
          svg.appendChild(vTxt);

          const xTxt = svgEl("text", {
            x: cx,
            y: H - 14,
            fill: "#94a3b8",
            "font-size": 9.5,
            "text-anchor": "middle",
            "font-family": "monospace",
          });
          xTxt.textContent = item.label.length > 11 ? item.label.slice(0, 10) + ".." : item.label;
          svg.appendChild(xTxt);
        });

        container.appendChild(svg);
      }

      function renderExperiment() {
        const exp = state.currentExperiment;
        const tbody = document.getElementById("trials-tbody");
        clearNode(tbody);
        if (!exp) {
          document.getElementById("exp-base-sharpe").textContent = "—";
          document.getElementById("exp-id-label").textContent = "No experiment loaded";
          document.getElementById("exp-selected").textContent = "—";
          document.getElementById("exp-selected-ver").textContent = "Version: —";
          document.getElementById("exp-holdout-sharpe").textContent = "—";
          document.getElementById("exp-holdout-dd").textContent = "Holdout DD: —";
          document.getElementById("exp-acceptance").textContent = "—";
          document.getElementById("exp-rejection").textContent = "Rejection: —";
          document.getElementById("exp-promoted").textContent = "—";
          tbody.appendChild(el("tr", null, el("td", { colspan: 9, class: "empty-row", text: "Run or load an experiment to inspect candidate trials." })));
          renderSharpeChart(null);
          return;
        }

        const baseSharpe = exp.baseline_val ? exp.baseline_val.sharpe : null;
        document.getElementById("exp-base-sharpe").textContent = fmtNum(baseSharpe, 3);
        document.getElementById("exp-id-label").textContent = "Experiment: " + exp.experiment_id;
        document.getElementById("exp-selected").textContent = exp.selected_model || "None";
        document.getElementById("exp-selected-ver").textContent = exp.selected_version ? ("Version: v" + exp.selected_version) : "No candidate selected";
        document.getElementById("exp-holdout-sharpe").textContent = exp.holdout_eval ? fmtNum(exp.holdout_eval.sharpe, 3) : "—";
        document.getElementById("exp-holdout-dd").textContent = exp.holdout_eval ? ("Holdout DD: " + fmtPct(exp.holdout_eval.max_drawdown)) : "Holdout untouched / skipped";

        const accEl = document.getElementById("exp-acceptance");
        accEl.textContent = exp.acceptance_passed ? "PASSED" : "REJECTED";
        accEl.className = "kpi-value " + (exp.acceptance_passed ? "text-ok" : "text-err");
        document.getElementById("exp-rejection").textContent = exp.rejection_reason ? ("Reason: " + exp.rejection_reason) : "All gates satisfied";

        const promEl = document.getElementById("exp-promoted");
        promEl.textContent = exp.promoted ? "PROMOTED" : (exp.acceptance_passed ? "VALIDATED ONLY" : "NOT PROMOTED");
        promEl.className = "kpi-value " + (exp.promoted ? "text-ok" : (exp.acceptance_passed ? "text-warn" : "text-err"));

        const trials = Array.isArray(exp.trials) ? exp.trials : [];
        if (!trials.length) {
          tbody.appendChild(el("tr", null, el("td", { colspan: 9, class: "empty-row", text: "Experiment contains no trials." })));
        } else {
          trials.forEach(function (t) {
            const vm = t.val_metrics || {};
            const sm = t.stress_metrics || {};
            const sb = t.stress_battery || {};
            const cv = t.cv_metrics || t.purged_cv || {};
            const cvSharpe = cv.mean_sharpe ?? t.purged_cv_sharpe ?? vm.purged_cv_sharpe ?? null;
            const stressDd = sm.max_drawdown ?? sb.worst_drawdown ?? null;
            const isSel = exp.selected_model === t.model_id && (t.selected || exp.trials.filter(function (x) { return x.model_id === t.model_id; }).length === 1);
            const badgeText = isSel && exp.promoted ? "PROMOTED" : (t.validation_passed ? "PASSED" : "REJECTED");
            const badgeStatus = isSel && exp.promoted ? "active" : (t.validation_passed ? "validated" : "rejected");

            tbody.appendChild(el("tr", null, [
              el("td", { class: "mono", text: t.model_id }),
              el("td", { class: "mono", text: t.framework }),
              el("td", { class: "mono", text: t.round_num ?? 1 }),
              el("td", { class: "mono", text: fmtNum(vm.sharpe, 3) }),
              el("td", { class: "mono", text: fmtNum(t.val_sharpe_gain, 3) }),
              el("td", { class: "mono", text: fmtNum(vm.dsr, 3) }),
              el("td", { class: "mono", text: fmtNum(cvSharpe, 3) }),
              el("td", { class: "mono", text: fmtPct(stressDd) }),
              el("td", null, statusBadge(badgeText === "PROMOTED" ? "active" : badgeStatus)),
            ]));
          });
        }
        renderSharpeChart(exp);
      }

      function renderHypotheses() {
        const tbody = document.getElementById("hypotheses-tbody");
        clearNode(tbody);
        if (!state.hypotheses.length) {
          tbody.appendChild(el("tr", null, el("td", { colspan: 5, class: "empty-row", text: "No hypotheses recorded yet." })));
          return;
        }
        state.hypotheses.forEach(function (h) {
          tbody.appendChild(el("tr", null, [
            el("td", { class: "mono", text: h.round_num ?? "—" }),
            el("td", { class: "mono", title: h.hypothesis_id, text: shortHash(h.hypothesis_id) }),
            el("td", { class: "mono", text: h.model_id }),
            el("td", null, statusBadge(h.outcome || "recorded")),
            el("td", { class: "wrap", text: h.rationale || "—" }),
          ]));
        });
      }

      function renderDrawdownGauge(dd, maxDd, rbDd, statusText) {
        const container = document.getElementById("drawdown-gauge-container");
        clearNode(container);
        const pct = Math.max(0, Math.min(1, Number(dd || 0)));
        const limit = Math.max(0.01, Number(rbDd || maxDd || 0.15));
        const ratio = Math.min(1, pct / limit);
        const color = statusText === "halted" || statusText === "killed" ? "#f43f5e" : (ratio > 0.75 ? "#f59e0b" : "#10b981");

        const svg = svgEl("svg", { viewBox: "0 0 160 95", width: "160", height: "95", role: "img", "aria-label": "Drawdown gauge" });
        // Semicircle track (radius 60, center 80,80)
        svg.appendChild(svgEl("path", { d: "M 20 80 A 60 60 0 0 1 140 80", fill: "none", stroke: "#1e2c40", "stroke-width": 12, "stroke-linecap": "round" }));
        const angle = Math.PI * (1 - ratio);
        const ex = 80 + 60 * Math.cos(angle);
        const ey = 80 - 60 * Math.sin(angle);
        if (ratio > 0.001) {
          svg.appendChild(svgEl("path", { d: "M 20 80 A 60 60 0 0 1 " + ex.toFixed(2) + " " + ey.toFixed(2), fill: "none", stroke: color, "stroke-width": 12, "stroke-linecap": "round" }));
        }
        const valText = svgEl("text", { x: 80, y: 70, fill: "#e6edf7", "font-size": 16, "font-weight": "700", "text-anchor": "middle", "font-family": "monospace" });
        valText.textContent = (pct * 100).toFixed(2) + "%";
        svg.appendChild(valText);
        const subText = svgEl("text", { x: 80, y: 86, fill: "#94a3b8", "font-size": 9.5, "text-anchor": "middle", "font-family": "monospace" });
        subText.textContent = "Limit " + (limit * 100).toFixed(1) + "%";
        svg.appendChild(subText);
        container.appendChild(svg);
      }

      function renderLineSvg(containerId, values, opts) {
        const container = document.getElementById(containerId);
        clearNode(container);
        if (!values || values.length < 2) {
          container.appendChild(el("div", { class: "empty-row", text: "Step at least 2 bars to plot curve." }));
          return;
        }
        const W = 580;
        const H = 180;
        const padL = 58;
        const padR = 14;
        const padT = 14;
        const padB = 24;
        const plotW = W - padL - padR;
        const plotH = H - padT - padB;

        let minV = Math.min.apply(null, values);
        let maxV = Math.max.apply(null, values);
        if (Math.abs(maxV - minV) < 1e-6) {
          maxV += 1;
          minV -= 1;
        } else {
          const m = (maxV - minV) * 0.1;
          maxV += m;
          minV -= m;
        }

        function xOf(i) {
          return padL + (i / (values.length - 1)) * plotW;
        }
        function yOf(v) {
          return padT + ((maxV - v) / (maxV - minV)) * plotH;
        }

        const svg = svgEl("svg", { class: "chart-svg", viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": opts.label });
        for (let g = 0; g <= 3; g++) {
          const v = minV + ((maxV - minV) * g) / 3;
          const y = yOf(v);
          svg.appendChild(svgEl("line", { x1: padL, y1: y, x2: W - padR, y2: y, stroke: "#1e2c40", "stroke-width": 1 }));
          const lbl = svgEl("text", { x: padL - 6, y: y + 3, fill: "#94a3b8", "font-size": 9.5, "text-anchor": "end", "font-family": "monospace" });
          lbl.textContent = opts.format ? opts.format(v) : v.toFixed(2);
          svg.appendChild(lbl);
        }

        const pts = values.map(function (v, idx) {
          return xOf(idx).toFixed(2) + "," + yOf(v).toFixed(2);
        }).join(" ");

        const baseLineY = opts.areaToTop ? padT : (padT + plotH);
        const areaPts = xOf(0).toFixed(2) + "," + baseLineY + " " + pts + " " + xOf(values.length - 1).toFixed(2) + "," + baseLineY;
        svg.appendChild(svgEl("polygon", { points: areaPts, fill: opts.fill }));
        svg.appendChild(svgEl("polyline", { points: pts, fill: "none", stroke: opts.stroke, "stroke-width": 2, "stroke-linejoin": "round" }));

        container.appendChild(svg);
      }

      function renderPaperSession() {
        const s = state.currentSession;
        const orders = state.currentOrders || [];
        const tbody = document.getElementById("orders-tbody");
        clearNode(tbody);

        if (!s) {
          renderDrawdownGauge(0, 0.2, 0.15, "armed");
          document.getElementById("rg-status").textContent = "NO SESSION";
          document.getElementById("rg-status").className = "v muted";
          document.getElementById("rg-equity").textContent = "—";
          document.getElementById("rg-position").textContent = "—";
          document.getElementById("rg-drawdown").textContent = "—";
          document.getElementById("equity-chart-meta").textContent = "0 fills";
          renderLineSvg("equity-chart-container", [], { label: "Equity curve" });
          renderLineSvg("drawdown-chart-container", [], { label: "Drawdown curve" });
          tbody.appendChild(el("tr", null, el("td", { colspan: 10, class: "empty-row", text: "Create or select a paper trading session to inspect fills and risk events." })));
          return;
        }

        const st = s.state || {};
        const lastOrder = orders.length ? orders[orders.length - 1] : null;
        const equity = st.equity ?? (lastOrder ? lastOrder.equity : (s.initial_capital ?? 100000));
        const dd = st.drawdown ?? st.max_drawdown ?? (lastOrder ? lastOrder.drawdown : 0);
        const pos = st.position ?? st.prev_pos ?? (lastOrder ? lastOrder.filled_pos : 0);
        const statusStr = String(s.status || "active").toLowerCase();

        const rgEl = document.getElementById("rg-status");
        rgEl.textContent = statusStr.toUpperCase();
        rgEl.className = "v " + (statusStr === "halted" || statusStr === "killed" ? "text-err" : (statusStr === "active" ? "text-ok" : "text-warn"));
        document.getElementById("rg-equity").textContent = fmtMoney(equity);
        document.getElementById("rg-position").textContent = fmtNum(pos, 4);
        document.getElementById("rg-drawdown").textContent = fmtPct(dd, 2);

        renderDrawdownGauge(dd, st.max_drawdown_limit || 0.2, st.auto_rollback_drawdown || 0.15, statusStr);

        document.getElementById("equity-chart-meta").textContent = orders.length + " fill(s) · " + s.model_id + " v" + s.version;
        const eqSeries = orders.map(function (o) { return Number(o.equity); });
        const ddSeries = orders.map(function (o) { return -Number(o.drawdown || 0) * 100; });

        renderLineSvg("equity-chart-container", eqSeries, {
          label: "Paper equity curve",
          stroke: "#10b981",
          fill: "rgba(16, 185, 129, 0.14)",
          format: function (v) { return "$" + Math.round(v).toLocaleString("en-US"); },
        });

        renderLineSvg("drawdown-chart-container", ddSeries, {
          label: "Paper drawdown curve",
          stroke: "#f43f5e",
          fill: "rgba(244, 63, 94, 0.16)",
          areaToTop: true,
          format: function (v) { return v.toFixed(1) + "%"; },
        });

        if (!orders.length) {
          tbody.appendChild(el("tr", null, el("td", { colspan: 10, class: "empty-row", text: "Session active. Step bars to execute paper fills." })));
          return;
        }
        orders.slice().reverse().slice(0, 100).forEach(function (o) {
          tbody.appendChild(el("tr", null, [
            el("td", { class: "mono", text: o.order_id ?? "—" }),
            el("td", { class: "mono", text: o.bar_ts }),
            el("td", { class: "mono", text: fmtNum(o.signal, 4) }),
            el("td", { class: "mono", text: fmtNum(o.target_pos, 4) }),
            el("td", { class: "mono", text: fmtNum(o.filled_pos, 4) }),
            el("td", { class: "mono", text: fmtMoney(o.fill_cost) }),
            el("td", { class: "mono " + (Number(o.step_pnl) >= 0 ? "text-ok" : "text-err"), text: fmtMoney(o.step_pnl) }),
            el("td", { class: "mono", text: fmtMoney(o.equity) }),
            el("td", { class: "mono", text: fmtPct(o.drawdown) }),
            el("td", null, o.risk_event ? statusBadge(o.risk_event) : el("span", { class: "muted", text: "none" })),
          ]));
        });
      }

      function renderTelemetry() {
        const t = state.telemetry;
        const tbody = document.getElementById("telemetry-endpoints-tbody");
        clearNode(tbody);
        if (!t) {
          ["tel-requests", "tel-p50", "tel-p95"].forEach(function (id) {
            document.getElementById(id).textContent = "—";
          });
          tbody.appendChild(el("tr", null, el("td", { colspan: 5, class: "empty-row", text: "No endpoint telemetry recorded yet." })));
          return;
        }
        const total = t.total_requests ?? t.request_count ?? 0;
        const p50 = t.p50_ms ?? t.p50_latency_ms ?? 0;
        const p95 = t.p95_ms ?? t.p95_latency_ms ?? 0;
        document.getElementById("tel-requests").textContent = String(total);
        document.getElementById("tel-p50").textContent = fmtNum(p50, 2) + " ms";
        document.getElementById("tel-p95").textContent = fmtNum(p95, 2) + " ms";
        if (!state.audit && (t.audit_count !== undefined || t.head_hmac)) {
          document.getElementById("tel-audit-count").textContent = String(t.audit_count ?? 0);
          document.getElementById("tel-head-hmac").textContent = shortHash(t.head_hmac);
        }

        const byEp = Array.isArray(t.endpoints) ? t.endpoints : (Array.isArray(t.by_endpoint) ? t.by_endpoint : []);
        if (!byEp.length) {
          tbody.appendChild(el("tr", null, el("td", { colspan: 5, class: "empty-row", text: "No per-endpoint telemetry rows yet." })));
        } else {
          byEp.forEach(function (ep) {
            tbody.appendChild(el("tr", null, [
              el("td", { class: "mono", text: ep.endpoint || ep.path || "—" }),
              el("td", { class: "mono", text: ep.count ?? ep.requests ?? 0 }),
              el("td", { class: "mono", text: fmtNum(ep.p50_ms ?? ep.avg_ms, 2) }),
              el("td", { class: "mono", text: fmtNum(ep.p95_ms ?? ep.max_ms, 2) }),
              el("td", { class: "mono", text: ep.errors ?? 0 }),
            ]));
          });
        }
      }

      function renderActivityLog() {
        const tbody = document.getElementById("console-log-tbody");
        clearNode(tbody);
        if (!state.activityLog.length) {
          tbody.appendChild(el("tr", null, el("td", { colspan: 4, class: "empty-row", text: "Console initialized." })));
          return;
        }
        state.activityLog.forEach(function (item) {
          const isOk = item.status.indexOf("OK") === 0;
          tbody.appendChild(el("tr", null, [
            el("td", { class: "mono", text: item.time }),
            el("td", { class: "mono", text: item.op }),
            el("td", { class: "mono " + (isOk ? "text-ok" : "text-err"), text: item.status }),
            el("td", { class: "wrap", text: item.detail }),
          ]));
        });
      }

      function renderPortfolioWeightsChart(portRes) {
        const container = document.getElementById("portfolio-weights-chart-container");
        clearNode(container);
        let items = [];
        if (portRes && portRes.final_weights) {
          if (Array.isArray(portRes.final_weights) && Array.isArray(portRes.symbols)) {
            items = portRes.symbols.map(function (sym, idx) {
              return { label: sym, weight: Number(portRes.final_weights[idx] || 0) };
            });
          } else if (typeof portRes.final_weights === "object") {
            const syms = Array.isArray(portRes.symbols) && portRes.symbols.length
              ? portRes.symbols
              : Object.keys(portRes.final_weights);
            items = syms.map(function (sym) {
              return { label: sym, weight: Number(portRes.final_weights[sym] || 0) };
            });
          }
        }
        if (!items.length) {
          container.appendChild(el("div", { class: "empty-row", text: "Run portfolio optimization to plot asset weights." }));
          return;
        }
        const W = 580;
        const H = 180;
        const padL = 48;
        const padR = 16;
        const padT = 18;
        const padB = 34;
        const plotW = W - padL - padR;
        const plotH = H - padT - padB;
        const maxAbs = Math.max(0.1, Math.max.apply(null, items.map(function (i) { return Math.abs(i.weight); })) * 1.25);

        function yOf(v) {
          return padT + ((maxAbs - v) / (2 * maxAbs)) * plotH;
        }

        const svg = svgEl("svg", { class: "chart-svg", viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Portfolio asset weights bar chart" });
        const yZero = yOf(0);
        [-maxAbs, 0, maxAbs].forEach(function (v) {
          const y = yOf(v);
          svg.appendChild(svgEl("line", { x1: padL, y1: y, x2: W - padR, y2: y, stroke: v === 0 ? "#3f587d" : "#1e2c40", "stroke-width": v === 0 ? 1.2 : 1 }));
          const lbl = svgEl("text", { x: padL - 6, y: y + 3, fill: "#94a3b8", "font-size": 9.5, "text-anchor": "end", "font-family": "monospace" });
          lbl.textContent = (v * 100).toFixed(0) + "%";
          svg.appendChild(lbl);
        });

        const slotW = plotW / items.length;
        const barW = Math.min(48, Math.max(14, slotW * 0.58));
        items.forEach(function (item, idx) {
          const cx = padL + slotW * (idx + 0.5);
          const x = cx - barW / 2;
          const yVal = yOf(item.weight);
          const yTop = Math.min(yZero, yVal);
          const h = Math.max(2, Math.abs(yVal - yZero));
          const fill = item.weight >= 0 ? "#10b981" : "#f43f5e";
          svg.appendChild(svgEl("rect", { x: x, y: yTop, width: barW, height: h, rx: 3, fill: fill, opacity: "0.9" }));
          const vTxt = svgEl("text", { x: cx, y: item.weight >= 0 ? (yTop - 4) : (yTop + h + 10), fill: "#e6edf7", "font-size": 9.5, "text-anchor": "middle", "font-family": "monospace" });
          vTxt.textContent = (item.weight * 100).toFixed(1) + "%";
          svg.appendChild(vTxt);
          const xTxt = svgEl("text", { x: cx, y: H - 10, fill: "#94a3b8", "font-size": 10, "text-anchor": "middle", "font-family": "monospace" });
          xTxt.textContent = item.label;
          svg.appendChild(xTxt);
        });
        container.appendChild(svg);
      }

      function renderPortfolioAndCv() {
        const p = state.portfolioResult;
        const cpcv = state.cpcvResult;
        const wf = state.walkForwardResult;

        if (!p) {
          document.getElementById("port-sharpe").textContent = "—";
          document.getElementById("port-ret").textContent = "Total Return: —";
          document.getElementById("port-turnover").textContent = "—";
          document.getElementById("port-dd").textContent = "Max DD: —";
          document.getElementById("port-net-exp").textContent = "—";
          document.getElementById("port-gross-lev").textContent = "Gross Leverage: —";
          document.getElementById("portfolio-equity-meta").textContent = "0 steps";
          renderPortfolioWeightsChart(null);
          renderLineSvg("portfolio-equity-chart-container", [], { label: "Portfolio equity curve" });
        } else {
          document.getElementById("port-sharpe").textContent = fmtNum(p.sharpe, 3);
          document.getElementById("port-ret").textContent = "Total Return: " + fmtPct(p.total_return);
          document.getElementById("port-turnover").textContent = fmtNum(p.avg_turnover, 3);
          document.getElementById("port-dd").textContent = "Max DD: " + fmtPct(p.max_drawdown);
          document.getElementById("port-net-exp").textContent = fmtNum(p.avg_net_exposure, 4);
          document.getElementById("port-gross-lev").textContent = "Gross Leverage: " + fmtNum(p.avg_gross_leverage, 3);
          document.getElementById("portfolio-equity-meta").textContent = (p.steps ?? 0) + " steps · " + (p.symbols ? p.symbols.join(", ") : "");
          renderPortfolioWeightsChart(p);
          renderLineSvg("portfolio-equity-chart-container", p.equity_curve || [], {
            label: "Portfolio equity curve",
            stroke: "#10b981",
            fill: "rgba(16, 185, 129, 0.14)",
            format: function (v) { return v.toFixed(3); },
          });
        }

        const pboBadge = document.getElementById("port-pbo-badge");
        if (!cpcv) {
          document.getElementById("cv-pbo").textContent = "—";
          document.getElementById("cv-mean-oos").textContent = "Mean OOS Sharpe: —";
          pboBadge.className = "pill";
          pboBadge.textContent = "PBO: —";
        } else {
          const pboVal = Number(cpcv.pbo ?? 1.0);
          document.getElementById("cv-pbo").textContent = fmtPct(pboVal, 1);
          document.getElementById("cv-mean-oos").textContent = "Mean OOS Sharpe: " + fmtNum(cpcv.mean_oos_sharpe, 3) + " (" + (cpcv.n_combinations ?? 0) + " splits)";
          pboBadge.className = "pill " + (pboVal <= 0.30 ? "ok" : (pboVal <= 0.50 ? "warn" : "err"));
          pboBadge.textContent = "PBO: " + fmtPct(pboVal, 1);
        }

        const wfBody = document.getElementById("wf-windows-tbody");
        clearNode(wfBody);
        if (!wf) {
          document.getElementById("wf-sharpe").textContent = "—";
          document.getElementById("wf-degrad").textContent = "Degradation: —";
          wfBody.appendChild(el("tr", null, el("td", { colspan: 3, class: "empty-row", text: "Run CPCV & Walk-Forward check to inspect rolling out-of-sample windows." })));
        } else {
          document.getElementById("wf-sharpe").textContent = fmtNum(wf.stitched_sharpe, 3);
          document.getElementById("wf-degrad").textContent = "Degradation: " + fmtNum(wf.degradation_ratio, 3);
          const wins = Array.isArray(wf.window_sharpes) ? wf.window_sharpes : [];
          if (!wins.length) {
            wfBody.appendChild(el("tr", null, el("td", { colspan: 3, class: "empty-row", text: "No walk-forward windows produced." })));
          } else {
            wins.forEach(function (ws, idx) {
              const sVal = Number(ws);
              wfBody.appendChild(el("tr", null, [
                el("td", { class: "mono", text: "Window " + (idx + 1) }),
                el("td", { class: "mono " + (sVal > 0 ? "text-ok" : "text-err"), text: fmtNum(sVal, 3) }),
                el("td", null, statusBadge(sVal > 0 ? "passed" : "rejected")),
              ]));
            });
          }
        }
      }

      function buildCausalSignalsFromBars(bars) {
        return bars.map(function (b, idx) {
          const look = Math.max(0, idx - 5);
          const ref = Number(bars[look].close || b.close);
          const ret5 = (Number(b.close) - ref) / Math.max(ref, 1e-8);
          return Number(Math.tanh(ret5 * 20.0).toFixed(6));
        });
      }

      async function handleRunPortfolio(evt) {
        evt.preventDefault();
        const nAssets = Number(document.getElementById("port-assets").value || 4);
        const count = Number(document.getElementById("port-bars").value || 160);
        const lookback = Number(document.getElementById("port-lookback").value || 40);
        const maxLev = Number(document.getElementById("port-max-lev").value || 1.0);
        const maxWt = Number(document.getElementById("port-max-wt").value || 0.35);
        const marketNeutral = document.getElementById("port-neutral").value === "true";
        const seed = Number(document.getElementById("port-seed").value || 42);

        const names = ["ALPHA", "BETA", "GAMMA", "DELTA", "EPSILON", "ZETA"].slice(0, nAssets);
        const regimes = ["predictable_momentum", "mean_reverting", "volatility_clustering", "predictable_momentum", "mean_reverting", "random_walk"];
        const universeBars = {};
        const signalsBySymbol = {};
        names.forEach(function (sym, idx) {
          const bars = generateSyntheticBars(regimes[idx % regimes.length], count, seed + idx * 17);
          universeBars[sym] = bars;
          signalsBySymbol[sym] = buildCausalSignalsFromBars(bars);
        });

        const btn = document.getElementById("btn-run-portfolio");
        btn.disabled = true;
        btn.textContent = "Optimizing...";
        try {
          state.portfolioResult = await apiFetch("/v1/portfolio/evaluate", {
            method: "POST",
            body: JSON.stringify({
              universe_bars: universeBars,
              signals_by_symbol: signalsBySymbol,
              lookback: lookback,
              max_leverage: maxLev,
              max_asset_weight: maxWt,
              market_neutral: marketNeutral,
            }),
          });
          renderPortfolioAndCv();
          showBanner("Portfolio optimization completed (" + names.length + " assets, Sharpe " + fmtNum(state.portfolioResult.sharpe, 3) + ").", "success");
        } catch (err) {
          if (err.name === "AbortError") return;
          showBanner("Portfolio evaluation failed: " + err.message, "error");
        } finally {
          btn.disabled = false;
          btn.textContent = "Run Portfolio Opt";
          updateRoleUI();
        }
      }

      async function handleRunCv(evt) {
        evt.preventDefault();
        const regime = document.getElementById("cv-regime").value;
        const count = Number(document.getElementById("cv-bars").value || 220);
        const nSplits = Number(document.getElementById("cv-splits").value || 6);
        const nTestGroups = Number(document.getElementById("cv-test-groups").value || 2);
        const trainWin = Number(document.getElementById("cv-train-win").value || 80);
        const testWin = Number(document.getElementById("cv-test-win").value || 20);
        const modelKind = document.getElementById("cv-model-kind").value;

        const dataset = {
          symbol: regime.toUpperCase().slice(0, 12),
          bars: generateSyntheticBars(regime, count, 42),
        };
        const btn = document.getElementById("btn-run-cv");
        btn.disabled = true;
        btn.textContent = "Evaluating...";
        try {
          state.cpcvResult = await apiFetch("/v1/cv/cpcv", {
            method: "POST",
            body: JSON.stringify({
              dataset: dataset,
              n_splits: nSplits,
              n_test_groups: nTestGroups,
            }),
          });
          state.walkForwardResult = await apiFetch("/v1/cv/walk-forward", {
            method: "POST",
            body: JSON.stringify({
              dataset: dataset,
              config: { experiment_id: "ui-wf-" + Date.now() },
              train_window: trainWin,
              test_window: testWin,
              expanding: true,
              model_kind: modelKind,
            }),
          });
          renderPortfolioAndCv();
          showBanner("CPCV & Walk-Forward check complete (PBO " + fmtPct(state.cpcvResult.pbo, 1) + ", Stitched WF Sharpe " + fmtNum(state.walkForwardResult.stitched_sharpe, 3) + ").", "success");
        } catch (err) {
          if (err.name === "AbortError") return;
          showBanner("CPCV / Walk-Forward failed: " + err.message, "error");
        } finally {
          btn.disabled = false;
          btn.textContent = "Run CPCV & Walk-Forward";
          updateRoleUI();
        }
      }

      function populateSelectors() {
        const expSel = document.getElementById("experiment-select");
        const prevExp = expSel.value;
        clearNode(expSel);
        expSel.appendChild(el("option", { value: "", text: "Stored Experiments (" + state.experiments.length + ")" }));
        state.experiments.forEach(function (e) {
          const eid = typeof e === "string" ? e : e.experiment_id;
          expSel.appendChild(el("option", { value: eid, text: eid + (e.selected_model ? (" · " + e.selected_model) : "") }));
        });
        if (prevExp) expSel.value = prevExp;

        const papSel = document.getElementById("paper-session-select");
        const prevPap = papSel.value;
        clearNode(papSel);
        papSel.appendChild(el("option", { value: "", text: "Paper Sessions (" + state.paperSessions.length + ")" }));
        state.paperSessions.forEach(function (s) {
          const sid = typeof s === "string" ? s : s.session_id;
          papSel.appendChild(el("option", { value: sid, text: sid + " (" + (s.status || "active") + ")" }));
        });
        if (prevPap) papSel.value = prevPap;

        if (state.activeDeployment && !document.getElementById("paper-model").value) {
          document.getElementById("paper-model").value = state.activeDeployment.model_id;
          document.getElementById("paper-ver").value = state.activeDeployment.version;
        }
      }

      async function refreshHealth() {
        try {
          state.health = await apiFetch("/health");
        } catch (_e) {
          state.health = null;
        }
        renderHealth();
      }

      async function refreshAuthenticatedData() {
        if (!state.token) return;
        const epoch = authEpoch;
        const tasks = [
          apiFetch("/v1/models").then(function (d) {
            state.models = d.models || [];
            state.activeDeployment = d.active_deployment || null;
          }),
          apiFetch("/v1/audit/verify").then(function (d) {
            state.audit = d;
          }),
          apiFetch("/v1/experiments").then(function (d) {
            state.experiments = Array.isArray(d) ? d : (d.experiments || []);
          }).catch(function () { if (epoch === authEpoch) state.experiments = []; }),
          apiFetch("/v1/hypotheses").then(function (d) {
            state.hypotheses = Array.isArray(d) ? d : (d.hypotheses || []);
          }).catch(function () { if (epoch === authEpoch) state.hypotheses = []; }),
          apiFetch("/v1/paper/sessions").then(function (d) {
            state.paperSessions = Array.isArray(d) ? d : (d.sessions || []);
          }).catch(function () { if (epoch === authEpoch) state.paperSessions = []; }),
          apiFetch("/v1/telemetry").then(function (d) {
            state.telemetry = d;
          }).catch(function () { if (epoch === authEpoch) state.telemetry = null; }),
        ];
        const results = await Promise.allSettled(tasks);
        if (epoch !== authEpoch) return;
        const rejected = results.find(function (r) { return r.status === "rejected"; });
        if (rejected && !state.models.length) {
          showBanner(rejected.reason.message || "Authentication or fetch error", "error");
        }
        renderModels();
        renderAudit();
        renderHypotheses();
        renderTelemetry();
        populateSelectors();
      }

      async function handlePromote(modelId, version) {
        try {
          await apiFetch("/v1/promote", {
            method: "POST",
            body: JSON.stringify({ model_id: modelId, version: Number(version), reason: "console_manual_promotion" }),
          });
          showBanner("Promoted " + modelId + " v" + version + " to active deployment.", "success");
          await refreshAuthenticatedData();
        } catch (err) {
          if (err.name === "AbortError") return;
          showBanner("Promote failed: " + err.message, "error");
        }
      }

      async function handleRollback() {
        const reason = document.getElementById("rollback-reason").value.trim() || "operator_rollback";
        try {
          const res = await apiFetch("/v1/rollback", {
            method: "POST",
            body: JSON.stringify({ reason: reason }),
          });
          showBanner("Rolled back to " + res.active_model + " v" + res.active_version + ".", "warn");
          await refreshAuthenticatedData();
        } catch (err) {
          if (err.name === "AbortError") return;
          showBanner("Rollback failed: " + err.message, "error");
        }
      }

      async function loadExperiment(expId) {
        if (!expId) return;
        try {
          state.currentExperiment = await apiFetch("/v1/experiments/" + encodeURIComponent(expId));
          const hyp = await apiFetch("/v1/hypotheses?experiment_id=" + encodeURIComponent(expId)).catch(function () { return null; });
          if (hyp) {
            state.hypotheses = Array.isArray(hyp) ? hyp : (hyp.hypotheses || []);
            renderHypotheses();
          }
          renderExperiment();
        } catch (err) {
          if (err.name === "AbortError") return;
          showBanner("Failed to load experiment: " + err.message, "error");
        }
      }

      async function handleRunLoop(evt) {
        evt.preventDefault();
        const expId = document.getElementById("exp-id").value.trim();
        const source = document.getElementById("exp-source").value;
        let dataset = null;
        try {
          if (source === "custom") {
            dataset = JSON.parse(document.getElementById("exp-custom-json").value);
          } else {
            const regime = document.getElementById("exp-regime").value;
            const count = Number(document.getElementById("exp-bars").value || 260);
            const seed = Number(document.getElementById("exp-seed").value || 42);
            dataset = {
              symbol: regime.toUpperCase().slice(0, 12),
              bars: generateSyntheticBars(regime, count, seed),
            };
          }
        } catch (err) {
          if (err.name === "AbortError") return;
          showBanner("Invalid dataset JSON: " + err.message, "error");
          return;
        }

        const config = {
          experiment_id: expId,
          max_rounds: Number(document.getElementById("exp-rounds").value || 1),
          feature_version: document.getElementById("exp-fver").value,
          min_sharpe_improvement: Number(document.getElementById("exp-min-imp").value || 0.05),
          min_dsr: Number(document.getElementById("exp-min-dsr").value || 0.5),
          max_stress_drawdown: Number(document.getElementById("exp-max-dd").value || 0.25),
          seed: Number(document.getElementById("exp-seed").value || 42),
        };

        const btn = document.getElementById("btn-run-loop");
        btn.disabled = true;
        btn.textContent = "Running...";
        try {
          const res = await apiFetch("/v1/loop/run", {
            method: "POST",
            body: JSON.stringify({ dataset: dataset, config: config }),
          });
          state.currentExperiment = res;
          renderExperiment();
          await refreshAuthenticatedData();
          showBanner(
            res.promoted
              ? ("Experiment " + expId + " promoted " + res.selected_model + " v" + res.selected_version)
              : ("Experiment " + expId + " completed (" + (res.rejection_reason || "validated only") + ")"),
            res.promoted ? "success" : "warn"
          );
        } catch (err) {
          if (err.name === "AbortError") return;
          showBanner("Improvement loop failed: " + err.message, "error");
        } finally {
          btn.disabled = false;
          btn.textContent = "Run Improvement Loop";
          updateRoleUI();
        }
      }

      async function loadPaperSession(sid) {
        if (!sid) return;
        try {
          const res = await apiFetch("/v1/paper/sessions/" + encodeURIComponent(sid));
          state.currentSession = res.session || res;
          state.currentOrders = res.orders || state.currentSession.orders || [];
          renderPaperSession();
        } catch (err) {
          if (err.name === "AbortError") return;
          showBanner("Failed to load paper session: " + err.message, "error");
        }
      }

      async function handleCreatePaper(evt) {
        evt.preventDefault();
        const body = {
          session_id: document.getElementById("paper-sid").value.trim(),
          model_id: document.getElementById("paper-model").value.trim(),
          version: Number(document.getElementById("paper-ver").value),
          initial_capital: Number(document.getElementById("paper-cap").value || 100000),
          auto_rollback_drawdown: Number(document.getElementById("paper-rb-dd").value || 0.15),
          risk_limits: {
            max_leverage: Number(document.getElementById("paper-max-lev").value || 1.0),
          },
        };
        try {
          const res = await apiFetch("/v1/paper/sessions", {
            method: "POST",
            body: JSON.stringify(body),
          });
          state.currentSession = res.session || res;
          state.currentOrders = res.orders || [];
          renderPaperSession();
          await refreshAuthenticatedData();
          document.getElementById("paper-session-select").value = body.session_id;
          showBanner("Started paper session " + body.session_id + ".", "success");
        } catch (err) {
          if (err.name === "AbortError") return;
          showBanner("Failed to create paper session: " + err.message, "error");
        }
      }

      async function handleStepPaper(evt) {
        evt.preventDefault();
        if (!state.currentSession) {
          showBanner("Select or create a paper session first.", "warn");
          return;
        }
        const sid = state.currentSession.session_id;
        const mode = document.getElementById("step-mode").value;
        let bars = [];
        try {
          if (mode === "custom") {
            bars = JSON.parse(document.getElementById("step-custom-json").value);
          } else {
            const regime = document.getElementById("step-regime").value;
            const count = Number(document.getElementById("step-count").value || 30);
            const lastTs = state.currentSession.last_bar_ts;
            const startMs = lastTs ? (new Date(lastTs).getTime() + 86400 * 1000) : Date.UTC(2025, 0, 1, 16, 0, 0);
            const st = state.currentSession.state || {};
            const startPrice = Number(st.last_close || 100.0);
            const seed = 100 + state.currentOrders.length;
            bars = generateSyntheticBars(regime, count, seed, startMs, startPrice);
          }
          const res = await apiFetch("/v1/paper/sessions/" + encodeURIComponent(sid) + "/step", {
            method: "POST",
            body: JSON.stringify({ bars: bars }),
          });
          await loadPaperSession(sid);
          await refreshAuthenticatedData();
          showBanner("Stepped paper session " + sid + " (" + (res.processed_count ?? bars.length) + " bar(s)).", "success");
        } catch (err) {
          if (err.name === "AbortError") return;
          showBanner("Paper step failed: " + err.message, "error");
        }
      }

      // Wire events
      document.getElementById("auth-form").addEventListener("submit", async function (evt) {
        evt.preventDefault();
        const tok = document.getElementById("token-input").value.trim();
        if (!tok) {
          showBanner("Enter a Bearer token first.", "warn");
          return;
        }
        clearPrivateState();
        state.token = tok;
        try {
          window.sessionStorage.setItem(TOKEN_KEY, tok);
        } catch (_e) {
          // Ignore storage restriction
        }
        state.detectedRole = "authenticated";
        hideBanner();
        updateRoleUI();
        await refreshHealth();
        await refreshAuthenticatedData();
      });

      document.getElementById("role-hint").addEventListener("change", function (evt) {
        state.roleHint = evt.target.value;
        updateRoleUI();
      });

      document.getElementById("btn-clear-token").addEventListener("click", function () {
        state.token = "";
        state.detectedRole = "unauthenticated";
        document.getElementById("token-input").value = "";
        clearPrivateState();
        try {
          window.sessionStorage.removeItem(TOKEN_KEY);
        } catch (_e) {
          // Ignore
        }
        updateRoleUI();
        showBanner("Disconnected Bearer token from memory and sessionStorage.", "warn");
      });

      document.getElementById("btn-refresh-all").addEventListener("click", async function () {
        await refreshHealth();
        await refreshAuthenticatedData();
      });

      document.getElementById("btn-dismiss-alert").addEventListener("click", hideBanner);
      document.getElementById("btn-rollback").addEventListener("click", handleRollback);
      document.getElementById("loop-form").addEventListener("submit", handleRunLoop);
      document.getElementById("paper-create-form").addEventListener("submit", handleCreatePaper);
      document.getElementById("paper-step-form").addEventListener("submit", handleStepPaper);
      document.getElementById("portfolio-form").addEventListener("submit", handleRunPortfolio);
      document.getElementById("cv-form").addEventListener("submit", handleRunCv);

      document.getElementById("btn-load-experiment").addEventListener("click", function () {
        loadExperiment(document.getElementById("experiment-select").value);
      });
      document.getElementById("btn-load-paper").addEventListener("click", function () {
        loadPaperSession(document.getElementById("paper-session-select").value);
      });
      document.getElementById("btn-verify-audit").addEventListener("click", async function () {
        try {
          state.audit = await apiFetch("/v1/audit/verify");
          renderAudit();
          showBanner(state.audit.valid ? "HMAC audit chain verified." : "HMAC audit chain integrity failure!", state.audit.valid ? "success" : "error");
        } catch (err) {
          if (err.name === "AbortError") return;
          showBanner("Audit verification error: " + err.message, "error");
        }
      });

      document.getElementById("exp-source").addEventListener("change", function (evt) {
        document.getElementById("custom-dataset-wrap").classList.toggle("hidden", evt.target.value !== "custom");
      });
      document.getElementById("step-mode").addEventListener("change", function (evt) {
        document.getElementById("step-custom-wrap").classList.toggle("hidden", evt.target.value !== "custom");
      });

      // Boot sequence
      try {
        const saved = window.sessionStorage.getItem(TOKEN_KEY);
        if (saved) {
          state.token = saved;
          document.getElementById("token-input").value = saved;
          state.detectedRole = "authenticated";
        }
      } catch (_e) {
        // Ignore
      }
      updateRoleUI();
      renderPaperSession();
      renderExperiment();
      renderPortfolioAndCv();
      refreshHealth().then(function () {
        if (state.token) refreshAuthenticatedData();
      });
    })();
  </script>
</body>
</html>
"""


def get_dashboard_html() -> str:
    """Return the self-contained, zero-CDN Project 81 Web Console HTML document."""
    return _DASHBOARD_HTML
