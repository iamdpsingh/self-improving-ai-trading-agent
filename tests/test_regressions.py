"""Regression coverage for permissions, portable model state and decision-time inputs."""

import copy
import json
import subprocess
import sys
from datetime import datetime

import numpy as np
import pytest
from fastapi.testclient import TestClient

from self_improving_trading_agent.api import create_app
from self_improving_trading_agent.artifacts import SCHEMA, predict_artifact
from self_improving_trading_agent.data import CausalMarketDataset, MarketBar, generate_regime_bars
from self_improving_trading_agent.loop import TradingAgentEngine, _train_and_predict
from self_improving_trading_agent.security import AgentDatabase, AgentError, AuthStore


def test_researcher_cannot_activate_or_spoof_promotion_authority(tmp_path):
    root = tmp_path / "agent"
    db = AgentDatabase(root)
    tokens = AuthStore(root).initialize()
    client = TestClient(create_app(str(root)))
    headers = {"Authorization": f"Bearer {tokens['researcher']}"}
    body = {
        "dataset": {"symbol": "MOM", "bars": generate_regime_bars(count=260, seed=7)},
        "config": {
            "experiment_id": "research",
            "actor": "admin",
            "min_dsr": 0.5,
            "min_sharpe_improvement": 0.05,
        },
    }
    forged = copy.deepcopy(body)
    forged["config"]["allow_promotion"] = True
    assert client.post("/v1/loop/run", headers=headers, json=forged).status_code == 400
    response = client.post("/v1/loop/run", headers=headers, json=body)
    assert response.status_code == 200
    result = response.json()
    assert result["acceptance_passed"] and not result["promoted"]
    with db.transaction() as conn:
        assert conn.execute("SELECT COUNT(*) FROM deployments").fetchone()[0] == 0
        assert conn.execute("SELECT status FROM models").fetchone()[0] == "validated"
    request = {"model_id": result["selected_model"], "version": result["selected_version"]}
    assert client.post("/v1/promote", headers=headers, json=request).status_code == 403
    assert (
        client.post(
            "/v1/promote", headers={"Authorization": f"Bearer {tokens['admin']}"}, json=request
        ).status_code
        == 200
    )
    admin_body = copy.deepcopy(body)
    admin_body["config"]["experiment_id"] = "admin-research"
    admin_body["dataset"]["bars"] = generate_regime_bars(
        count=260, seed=21, regime="mean_reverting"
    )
    admin_response = client.post(
        "/v1/loop/run", headers={"Authorization": f"Bearer {tokens['admin']}"}, json=admin_body
    )
    assert admin_response.status_code == 200 and admin_response.json()["promoted"]
    # Reload only persisted state; the fitted sklearn object is gone.
    engine = TradingAgentEngine(AgentDatabase(root))
    rows = CausalMarketDataset.model_validate(body["dataset"]).build_features_and_splits()[
        "x_holdout"
    ]
    assert np.isfinite(engine.predict(request["model_id"], request["version"], rows)).all()


@pytest.mark.parametrize("kind", ["ridge_alpha", "hist_gbm", "pytorch_mlp"])
def test_all_fitted_predictors_reload_in_fresh_process(tmp_path, kind):
    splits = CausalMarketDataset(
        symbol="X", bars=generate_regime_bars(count=200)
    ).build_features_and_splits()
    trained = _train_and_predict(
        kind, splits["x_train"], splits["y_train"], splits["x_val"], splits["x_holdout"], 42
    )
    artifact = {
        "schema": SCHEMA,
        **{k: trained[k] for k in ("framework", "weights", "mean", "scale", "gain")},
    }
    np.testing.assert_allclose(
        predict_artifact(artifact, splits["x_holdout"]),
        trained["holdout_signals"],
        atol=1e-5,
        rtol=1e-5,
    )
    path = tmp_path / "predict.json"
    path.write_text(json.dumps({"artifact": artifact, "rows": splits["x_holdout"].tolist()}))
    code = "import json,sys; from self_improving_trading_agent.artifacts import predict_artifact; d=json.load(open(sys.argv[1])); print(json.dumps(predict_artifact(d['artifact'], d['rows']).tolist()))"
    result = subprocess.run(  # noqa: S603 — fixed local inference code
        [sys.executable, "-c", code, str(path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )  # noqa: S603 — fixed local inference code
    np.testing.assert_allclose(
        json.loads(result.stdout), trained["holdout_signals"], atol=1e-5, rtol=1e-5
    )


def test_delayed_publication_is_rejected_before_training():
    bars = generate_regime_bars(count=90)
    bars[25]["available_at"] = "2099-01-01T00:00:00Z"
    with pytest.raises(ValueError, match="decision time"):
        CausalMarketDataset(symbol="X", bars=bars)
    bars[25]["available_at"] = bars[25]["timestamp"].replace("00Z", "00.001Z")
    with pytest.raises(ValueError, match="decision time"):
        CausalMarketDataset(symbol="X", bars=bars)


def test_calendar_and_timezone_validation():
    bars = generate_regime_bars(count=800)
    for bar in bars:
        datetime.fromisoformat(bar["timestamp"].replace("Z", "+00:00"))
    b = copy.deepcopy(bars[0])
    b["available_at"] = "2025-01-01T11:00:00-05:00"
    assert MarketBar.model_validate(b).timestamp == MarketBar.model_validate(b).available_at
    b["timestamp"] = "2025-02-30T16:00:00Z"
    with pytest.raises(ValueError):
        MarketBar.model_validate(b)
    b["timestamp"] = "2025-01-01T16:00:00"
    with pytest.raises(ValueError, match="Timezone-aware"):
        MarketBar.model_validate(b)


def test_legacy_and_corrupt_models_fail_closed(tmp_path):
    db = AgentDatabase(tmp_path / "agent")
    engine = TradingAgentEngine(db)
    with pytest.raises(AgentError, match="integrity"):
        engine.predict("missing", 1, [[0] * 6])
    with pytest.raises(AgentError, match="incomplete"):
        predict_artifact({"weights": {"n_trees": 40}}, [[0] * 6])


@pytest.mark.parametrize(
    "change",
    [
        "rows",
        "scale",
        "coef",
        "nonfinite",
        "framework",
        "trees",
        "cycle",
        "child",
        "feature",
        "layers",
        "output",
    ],
)
def test_malformed_predictor_state_is_rejected(change):
    artifact = {
        "schema": SCHEMA,
        "framework": "sklearn_ridge",
        "mean": [0] * 6,
        "scale": [1] * 6,
        "gain": 1,
        "weights": {"coef": [1] * 6, "intercept": 0},
    }
    rows = [[0] * 6]
    if change == "rows":
        rows = [[0]]
    elif change == "scale":
        artifact["scale"] = [0] * 6
    elif change == "coef":
        artifact["weights"]["coef"] = [1]
    elif change == "nonfinite":
        artifact["weights"]["intercept"] = float("nan")
    elif change == "framework":
        artifact["framework"] = "unknown"
    elif change in {"layers", "output"}:
        artifact["framework"] = "pytorch_mlp"
        artifact["weights"] = {
            "layers": [{"weight": [[1] if change == "layers" else [1] * 6] * 2, "bias": [0, 0]}]
        }
    else:
        artifact["framework"] = "sklearn_hist_gbm"
        node = {"leaf": False, "value": 0, "feature": 0, "threshold": 0, "left": 0, "right": 0}
        if change == "feature":
            node["feature"] = 6
        elif change == "child":
            node["left"] = 5
        artifact["weights"] = {"baseline": 0, "trees": [] if change == "trees" else [[node]]}
    with pytest.raises(AgentError):
        predict_artifact(artifact, rows)
