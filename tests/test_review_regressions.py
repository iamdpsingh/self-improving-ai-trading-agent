"""Independent regression oracles for the seven 2026-12-05 review findings."""

import math
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from self_improving_trading_agent.api import create_app
from self_improving_trading_agent.data import generate_regime_bars
from self_improving_trading_agent.loop import (
    LoopConfig,
    TradingAgentEngine,
    _build_splits_compat,
    _train_and_predict,
)
from self_improving_trading_agent.paper import PaperTradingManager
from self_improving_trading_agent.portfolio import evaluate_portfolio
from self_improving_trading_agent.security import (
    AgentDatabase,
    AuthStore,
    canonical_json,
    now_utc,
    sha256_hex,
)
from self_improving_trading_agent.simulator import (
    RiskLimits,
    build_synthetic_l2_book,
    evaluate_strategy,
    simulate_l2_execution,
)


def bar(day, close=100.0):
    ts = (datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=day)).isoformat()
    return dict(
        timestamp=ts, available_at=ts, open=close, high=close, low=close, close=close, volume=1000.0
    )


@pytest.fixture
def deployment(tmp_path):
    db = AgentDatabase(tmp_path / "agent")
    tokens = AuthStore(db.root).initialize()
    engine = TradingAgentEngine(db)
    for name in ["old", "new"]:
        art = dict(
            schema="trading-agent-predictor-v1",
            framework="sklearn_ridge",
            model_id=name,
            version=1,
            mean=[0.0] * 6,
            scale=[1.0] * 6,
            gain=1.0,
            weights={"coef": [0.0] * 6, "intercept": math.atanh(0.75)},
        )
        body = canonical_json(art)
        with db.transaction() as conn:
            conn.execute(
                "INSERT INTO models VALUES (?,?,?,?,?,?,?,?)",
                (
                    name,
                    1,
                    "sklearn_ridge",
                    sha256_hex(body.encode()),
                    "{}",
                    body,
                    "validated",
                    now_utc(),
                ),
            )
        engine.promote(name, 1, actor="admin", reason="controlled regression fixture")
    return db, tokens, engine


@pytest.mark.parametrize("model", ["old", "new"])
def test_researcher_paper_halt_never_changes_global_deployment(deployment, model):
    db, tokens, engine = deployment
    before = engine.list_models()["active_deployment"]
    with TestClient(create_app(str(db.root))) as client:
        headers = {"Authorization": "Bearer " + tokens["researcher"]}
        assert (
            client.post("/v1/rollback", headers=headers, json={"reason": "denied"}).status_code
            == 403
        )
        assert (
            client.post(
                "/v1/paper/sessions",
                headers=headers,
                json={
                    "session_id": "controlled",
                    "model_id": model,
                    "version": 1,
                    "auto_rollback_drawdown": 0.05,
                    "risk_limits": {"max_drawdown": 0.9, "cost_bps": 0, "impact_bps": 0},
                },
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/v1/paper/sessions/controlled/step",
                headers=headers,
                json={"bars": [bar(0), bar(1)]},
            ).status_code
            == 200
        )
        response = client.post(
            "/v1/paper/sessions/controlled/step", headers=headers, json={"bars": [bar(2, 25)]}
        )
        assert response.status_code == 200
        result = response.json()
        assert result["status"] == "halted"
        assert result["rollback_triggered"] is False
        assert result["equity"] == pytest.approx(43750)
        assert result["position"] == pytest.approx(0.75)
    assert engine.list_models()["active_deployment"] == before


def test_outage_retains_inventory_and_persists_marked_loss(deployment):
    db, _, engine = deployment
    manager = PaperTradingManager(db, engine)
    manager.create_session(
        "outage",
        "new",
        1,
        max_stale_seconds=86400,
        auto_rollback_drawdown=0.9,
        risk_limits={"max_drawdown": 0.9, "cost_bps": 0, "impact_bps": 0},
    )
    manager.step_session("outage", [bar(0), bar(1)])
    result = manager.step_session("outage", [bar(11, 25)])
    assert result["status"] == "halted"
    assert result["halt_reason"] == "stale_market_data_outage"
    assert result["equity"] == pytest.approx(43750)
    assert result["position"] == pytest.approx(0.75)
    assert result["orders"][0]["step_pnl"] == pytest.approx(-56250)
    restored = PaperTradingManager(
        AgentDatabase(db.root), TradingAgentEngine(AgentDatabase(db.root))
    )
    assert restored.get_session("outage")["state"]["equity"] == pytest.approx(43750)
    replay = restored.step_session("outage", [bar(11, 25)])
    assert replay["processed_count"] == 0
    assert replay["skipped_count"] == 1
    assert replay["equity"] == pytest.approx(43750)


@pytest.mark.parametrize("future_volume", [1.0, 100000.0])
def test_future_volume_cannot_change_historical_execution(future_volume):
    volumes = np.full(30, 100.0)
    altered = volumes.copy()
    altered[10:] = future_volume
    limits = RiskLimits(cost_bps=0, impact_bps=0, max_volume_participation=0.25)
    results = [
        evaluate_strategy(np.ones(30), np.full(30, 0.01), limits, volumes=v, return_curve=True)
        for v in [volumes, altered]
    ]
    assert results[0]["net_returns"][:10] == results[1]["net_returns"][:10]
    assert results[0]["equity_curve"][:10] == results[1]["equity_curve"][:10]


@pytest.mark.parametrize("volume", [0.0, 0.001])
def test_l2_executable_quantity_controls_pnl_and_fill_statistics(volume):
    limits = RiskLimits(cost_bps=0, impact_bps=0, use_l2_microstructure=True)
    book = build_synthetic_l2_book(100, volume, spread_bps=2)
    fill = simulate_l2_execution(1, book, reference_notional=100000)
    result = evaluate_strategy(
        np.ones(12), np.full(12, 0.01), limits, volumes=np.full(12, volume), return_curve=True
    )
    executable = fill["filled_fraction"]
    expected_first = executable * (0.01 - fill["slippage_bps"] * 1e-4)
    assert result["net_returns"][0] == pytest.approx(expected_first, abs=1e-15)
    assert result["fill_rate"] < 1e-5


@pytest.mark.parametrize("cost_bps", [0.0, 15.0])
def test_portfolio_matches_independent_holdings_and_cash_oracle(cost_bps):
    universe = {
        "A": [bar(i, 100 * 1.05**i) for i in range(40)],
        "B": [bar(i, 100 * 0.95**i) for i in range(40)],
    }
    weights = np.array([0.35, -0.35])
    with patch(
        "self_improving_trading_agent.portfolio.optimize_portfolio_weights",
        return_value={"weights": weights},
    ):
        result = evaluate_portfolio(
            universe, {s: [1.0] * 40 for s in universe}, lookback=5, cost_bps=cost_bps, impact_bps=0
        )
    # Independently trade dollar holdings and debit costs from cash, then mark prices.
    holdings = np.zeros(2)
    cash = 1.0
    curve, turnover = [], []
    for _ in range(result["steps"]):
        nav = cash + holdings.sum()
        desired_dollars = weights * nav
        trades = desired_dollars - holdings
        turnover.append(np.abs(trades).sum() / nav)
        cash -= trades.sum() + np.abs(trades).sum() * cost_bps * 1e-4
        holdings = desired_dollars * np.array([1.05, 0.95])
        curve.append(cash + holdings.sum())
    assert result["equity_curve"] == pytest.approx(curve)
    assert result["avg_turnover"] == pytest.approx(np.mean(turnover))
    assert sum(turnover) > 0.7
    assert list(result["final_weights"].values()) == pytest.approx(holdings / curve[-1])


def test_actual_failed_latency_stress_prevents_promotion(tmp_path):
    engine = TradingAgentEngine(AgentDatabase(tmp_path / "stress"))
    result = engine.run_improvement_loop(
        {
            "symbol": "SYNTH",
            "bars": generate_regime_bars(count=2400, seed=21, regime="mean_reverting"),
        },
        {"experiment_id": "failed-latency", "candidate_families": ["ridge_alpha"]},
    )
    assert result["trials"][0]["stress_battery"]["any_killed"] is True
    assert result["trials"][0]["validation_passed"] is False
    assert result["promoted"] is False
    assert engine.list_models()["active_deployment"] is None


@pytest.mark.parametrize("rounds", [1, 2])
@pytest.mark.parametrize("killed", [False, True])
def test_failed_stress_cannot_be_reaccepted_by_cumulative_gate(tmp_path, rounds, killed):
    engine = TradingAgentEngine(AgentDatabase(tmp_path / "stress"))
    failed = {
        "scenarios": {},
        "worst_drawdown": 0.9,
        "any_killed": killed,
        "all_passed": not killed,
    }
    with patch("self_improving_trading_agent.loop.run_stress_battery", return_value=failed):
        result = engine.run_improvement_loop(
            {"symbol": "SYNTH", "bars": generate_regime_bars(count=260, seed=7)},
            {"experiment_id": "failed-stress", "max_rounds": rounds},
        )
    assert result["promoted"] is False
    assert all(not trial["validation_passed"] for trial in result["trials"])


@pytest.mark.parametrize("nested", [False, True])
def test_ensemble_cv_retrains_components_and_reports_actual_folds(tmp_path, nested):
    _, splits = _build_splits_compat(
        {"symbol": "SYNTH", "bars": generate_regime_bars(count=260, seed=7)}, "v1"
    )
    components = []
    for kind in ["ridge_alpha", "elastic_net"]:
        candidate = _train_and_predict(
            kind, splits["x_train"], splits["y_train"], splits["x_val"], splits["x_holdout"], 42
        )
        components.append(
            (0.5, {"model_id": kind, "kind": kind, "params": {}, "cand_obj": candidate})
        )
    if nested:
        child_recipe = {
            "kind": "weighted_ensemble",
            "params": {"gain": 0.8},
            "components": [
                [weight, {"kind": entry["kind"], "params": entry["params"]}]
                for weight, entry in components
            ],
        }
        from self_improving_trading_agent.loop import _build_weighted_ensemble

        child = _build_weighted_ensemble(
            components,
            x_tr=splits["x_train"],
            gain=0.8,
            feature_version="v1",
            feature_names=splits["feature_names"],
        )
        components[0] = (0.5, {"model_id": "child", "fit_spec": child_recipe, "cand_obj": child})
    engine = TradingAgentEngine(AgentDatabase(tmp_path / "ensemble"))
    cfg = LoopConfig(
        experiment_id="ensemble", enable_cpcv=True, max_pbo=0, min_positive_folds=1, min_cv_sharpe=0
    )
    with patch(
        "self_improving_trading_agent.loop._train_and_predict", wraps=_train_and_predict
    ) as fit:
        result = engine._evaluate_candidate(
            spec={
                "kind": "weighted_ensemble",
                "model_id": "ens",
                "components": components,
                "params": {"gain": 0.95},
                "rationale": "regression",
            },
            round_num=2,
            splits=splits,
            cfg=cfg,
            n_trials=3,
            base_val={"sharpe": 0},
        )
    assert result["cv_metrics"]["folds"] == 4
    assert len(result["cv_metrics"]["fold_sharpes"]) == 4
    assert result["cpcv_metrics"]["n_combinations"] == 15
    assert len(result["cpcv_metrics"]["oos_sharpes"]) == 15
    assert fit.call_count == (3 if nested else 2) * (4 + 15)
    assert all(len(call.args[1]) < len(splits["x_train"]) for call in fit.call_args_list)
