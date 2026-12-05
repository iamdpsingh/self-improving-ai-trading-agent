"""Unit and integration tests for Project 81 zero-CDN Web Console UI and API routes."""

from __future__ import annotations

import re
from html.parser import HTMLParser

import pytest
from fastapi.testclient import TestClient

from self_improving_trading_agent.api import create_app
from self_improving_trading_agent.dashboard import get_dashboard_html
from self_improving_trading_agent.data import generate_regime_bars
from self_improving_trading_agent.security import AgentDatabase, AuthStore


class _StructureValidator(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags: list[str] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]):
        self.tags.append(tag)
        for k, v in attrs:
            if k == "id" and v:
                self.ids.add(v)


def _has_route(app, path: str) -> bool:
    return any(getattr(r, "path", None) == path for r in app.routes)


def test_dashboard_html_structure_and_zero_cdn():
    html = get_dashboard_html()
    assert isinstance(html, str)
    assert html.lstrip().startswith("<!DOCTYPE html>")
    assert "<html" in html and "</html>" in html
    assert "<style>" in html and "</style>" in html
    assert "<script>" in html and "</script>" in html

    # Zero-CDN / airgapped offline invariant: no external URLs or script/stylesheet links
    # (only the W3C SVG XML namespace URI is allowed for inline createElementNS)
    urls = re.findall(r"https?://[^\s'\"<>]+", html, flags=re.IGNORECASE)
    assert all(u == "http://www.w3.org/2000/svg" for u in urls)
    assert not re.search(r"<script[^>]+src=", html, flags=re.IGNORECASE)
    assert not re.search(r"<link[^>]+rel=['\"]?stylesheet", html, flags=re.IGNORECASE)
    for cdn in (
        "unpkg.com",
        "jsdelivr.net",
        "cdnjs.cloudflare.com",
        "fonts.googleapis.com",
        "cdn.tailwindcss.com",
        "chart.js",
        "d3js.org",
    ):
        assert cdn not in html.lower()

    parser = _StructureValidator()
    parser.feed(html)
    assert "header" in parser.tags
    assert "main" in parser.tags
    assert "form" in parser.tags


def test_dashboard_contains_all_required_console_sections():
    html = get_dashboard_html()
    parser = _StructureValidator()
    parser.feed(html)

    # Branding & non-live-trading boundary
    assert "Project 81" in html
    assert "Self-Improving AI Trading Agent" in html
    assert "NO LIVE ROUTING" in html

    # Required section IDs & controls
    expected_ids = {
        "pill-health",
        "pill-audit",
        "pill-role",
        "token-input",
        "role-hint",
        "section-governance",
        "btn-rollback",
        "models-tbody",
        "section-loop",
        "loop-form",
        "exp-regime",
        "exp-rounds",
        "exp-fver",
        "sharpe-chart-container",
        "trials-tbody",
        "hypotheses-tbody",
        "section-paper",
        "paper-create-form",
        "paper-step-form",
        "drawdown-gauge-container",
        "equity-chart-container",
        "drawdown-chart-container",
        "orders-tbody",
        "section-telemetry",
        "tel-requests",
        "tel-p50",
        "tel-p95",
        "tel-audit-count",
        "tel-head-hmac",
    }
    missing = expected_ids - parser.ids
    assert not missing, f"Missing expected console element IDs: {missing}"

    # Expected regimes & feature versions
    for regime in (
        "predictable_momentum",
        "mean_reverting",
        "random_walk",
        "crisis_shift",
        "volatility_clustering",
        "flash_crash",
    ):
        assert regime in html
    assert 'value="v1"' in html
    assert 'value="v2"' in html

    # Expected relative API routes
    for route in (
        "/health",
        "/v1/models",
        "/v1/promote",
        "/v1/rollback",
        "/v1/loop/run",
        "/v1/experiments",
        "/v1/hypotheses",
        "/v1/paper/sessions",
        "/v1/audit/verify",
        "/v1/telemetry",
    ):
        assert route in html


def test_dashboard_xss_safe_dom_and_auth_storage():
    html = get_dashboard_html()

    # Never use unsafe HTML injection sinks or dynamic eval
    for unsafe_sink in (
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "eval(",
    ):
        assert unsafe_sink not in html

    # Token must only live in memory / sessionStorage (never localStorage or URL query params)
    assert "sessionStorage" in html
    assert "localStorage" not in html
    assert "?token=" not in html

    # Verify safe DOM APIs and escaping helper are used
    assert "textContent" in html
    assert "createElementNS" in html
    assert "function escapeHtml" in html


def test_fastapi_dashboard_route_and_console_api_integration(tmp_path):
    root = tmp_path / "ui_api_root"
    AgentDatabase(root)
    tokens = AuthStore(root).initialize()
    app = create_app(str(root))

    if not _has_route(app, "/"):
        pytest.skip("GET / dashboard route pending @security_platform merge into api.py")

    client = TestClient(app)

    # 1. Dashboard served cleanly with security headers
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert resp.headers.get("x-content-type-options") == "nosniff"
    assert resp.headers.get("x-frame-options") == "DENY"
    assert resp.text == get_dashboard_html()

    # 2. Verify console-consumed API routes if merged
    admin_hdr = {"Authorization": f"Bearer {tokens['admin']}"}
    viewer_hdr = {"Authorization": f"Bearer {tokens['viewer']}"}

    if _has_route(app, "/v1/experiments") and _has_route(app, "/v1/hypotheses"):
        assert client.get("/v1/experiments").status_code == 401
        assert client.get("/v1/experiments", headers=viewer_hdr).status_code == 200
        assert client.get("/v1/hypotheses", headers=viewer_hdr).status_code == 200

    if _has_route(app, "/v1/telemetry"):
        assert client.get("/v1/telemetry").status_code == 401
        tel = client.get("/v1/telemetry", headers=viewer_hdr)
        assert tel.status_code == 200
        assert "total_requests" in tel.json() or "request_count" in tel.json()

    if _has_route(app, "/v1/paper/sessions"):
        bars = generate_regime_bars(count=200, seed=7, regime="predictable_momentum")
        loop_resp = client.post(
            "/v1/loop/run",
            headers=admin_hdr,
            json={
                "dataset": {"symbol": "MOM", "bars": bars},
                "config": {
                    "experiment_id": "ui-int-exp-1",
                    "min_sharpe_improvement": 0.05,
                    "min_dsr": 0.5,
                },
            },
        )
        assert loop_resp.status_code == 200
        sel = loop_resp.json()
        if sel.get("selected_model") and sel.get("selected_version"):
            assert (
                client.post(
                    "/v1/paper/sessions",
                    headers=viewer_hdr,
                    json={
                        "session_id": "ui-paper-1",
                        "model_id": sel["selected_model"],
                        "version": sel["selected_version"],
                    },
                ).status_code
                == 403
            )
            sess_resp = client.post(
                "/v1/paper/sessions",
                headers=admin_hdr,
                json={
                    "session_id": "ui-paper-1",
                    "model_id": sel["selected_model"],
                    "version": sel["selected_version"],
                },
            )
            assert sess_resp.status_code == 200
            assert client.get("/v1/paper/sessions", headers=viewer_hdr).status_code == 200
            assert (
                client.get("/v1/paper/sessions/ui-paper-1", headers=viewer_hdr).status_code == 200
            )
