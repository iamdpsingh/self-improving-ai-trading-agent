"""Independent finite-value, request-budget and private-response boundary regressions."""

import json

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from self_improving_trading_agent.api import PredictRequest, create_app
from self_improving_trading_agent.data import MarketBar
from self_improving_trading_agent.security import AuthStore


@pytest.mark.parametrize("field", ["open", "high", "low", "close", "volume"])
@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_market_boundary_never_admits_nonfinite(field, value):
    raw = dict(
        timestamp="2026-01-01T00:00:00Z",
        available_at="2026-01-01T00:00:00Z",
        open=100.0,
        high=100.0,
        low=100.0,
        close=100.0,
        volume=100.0,
    )
    if value == float("inf") and field in {"open", "close", "low"}:
        raw.update(open=value, high=value, low=value, close=value)
    raw[field] = value
    with pytest.raises(ValidationError):
        MarketBar.model_validate(raw)


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_predict_schema_rejects_nonfinite_features(value):
    with pytest.raises(ValidationError):
        PredictRequest.model_validate(dict(model_id="fixture", version=1, rows=[[value] * 6]))


def test_invalid_prediction_body_is_redacted_not_serialization_failure(tmp_path):
    root = tmp_path / "agent"
    tokens = AuthStore(root).initialize()
    with TestClient(create_app(str(root)), raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/predict",
            headers={
                "Authorization": "Bearer " + tokens["viewer"],
                "Content-Type": "application/json",
            },
            content='{"model_id":"PRIVATE-MODEL-NAME","version":1,"rows":[[Infinity]]}',
        )
    assert response.status_code == 422
    assert "PRIVATE-MODEL-NAME" not in response.text and "Infinity" not in response.text


@pytest.mark.parametrize("headers", [{}, {"Content-Length": "3000000"}])
def test_total_request_byte_budget_before_domain_execution(tmp_path, headers):
    root = tmp_path / "agent"
    tokens = AuthStore(root).initialize()
    with TestClient(create_app(str(root)), raise_server_exceptions=False) as client:
        auth = {
            "Authorization": "Bearer " + tokens["admin"],
            "Content-Type": "application/json",
            **headers,
        }
        payload = json.dumps({"private": "x" * 2_000_001}).encode()
        # Generator produces a real request without a Content-Length header.
        response = client.post(
            "/v1/loop/run", headers=auth, content=iter([payload[:1000000], payload[1000000:]])
        )
    assert response.status_code == 413
    assert "x" * 100 not in response.text


@pytest.mark.parametrize("authenticated", [True, False])
def test_private_financial_api_success_and_denial_are_never_cacheable(tmp_path, authenticated):
    root = tmp_path / "agent"
    tokens = AuthStore(root).initialize()
    with TestClient(create_app(str(root))) as client:
        response = client.get(
            "/v1/models",
            headers={"Authorization": "Bearer " + tokens["viewer"]} if authenticated else {},
        )
    assert response.status_code == (200 if authenticated else 401)
    assert response.headers.get("cache-control") == "private, no-store"
    assert response.headers.get("x-content-type-options") == "nosniff"
