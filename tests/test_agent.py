"""Comprehensive unit, adversarial, API, backup/restore, and rollback tests for Project 81."""

import json
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

from self_improving_trading_agent.api import create_app
from self_improving_trading_agent.data import generate_regime_bars
from self_improving_trading_agent.loop import TradingAgentEngine
from self_improving_trading_agent.security import (
    AgentDatabase,
    AgentError,
    AuthStore,
    redact_secrets,
    verify_audit_chain,
)
from self_improving_trading_agent.simulator import RiskLimits, evaluate_strategy


def test_full_improvement_loop_promotion_rejection_and_rollback(tmp_path):
    db = AgentDatabase(tmp_path / "agent")
    eng = TradingAgentEngine(db)

    # 1. Predictable momentum regime promotes a learned model over fixed baseline
    mom_bars = generate_regime_bars(count=260, seed=7, regime="predictable_momentum")
    res1 = eng.run_improvement_loop(
        {"symbol": "MOM", "bars": mom_bars},
        {"experiment_id": "exp-1", "min_sharpe_improvement": 0.05, "min_dsr": 0.50},
    )
    assert res1["promoted"] is True
    assert res1["selected_model"] is not None
    assert res1["holdout_eval"]["risk_violations"] == 0

    # Holdout reuse must be rejected
    with pytest.raises(AgentError):
        eng.run_improvement_loop(
            {"symbol": "MOM", "bars": mom_bars},
            {"experiment_id": "exp-1b", "min_sharpe_improvement": 0.05, "min_dsr": 0.50},
        )

    # 2. Mean-reverting regime promotes a second active deployment so rollback can be tested
    mr_bars = generate_regime_bars(count=260, seed=21, regime="mean_reverting")
    res2 = eng.run_improvement_loop(
        {"symbol": "MR", "bars": mr_bars},
        {"experiment_id": "exp-2", "min_sharpe_improvement": 0.05, "min_dsr": 0.50},
    )
    assert res2["promoted"] is True

    # Rollback restores previous deployment (exp-1's model)
    rb = eng.rollback(actor="admin", reason="drift_detected")
    assert rb["rolled_back"] is True
    assert rb["active_model"] == res1["selected_model"]
    assert rb["active_version"] == res1["selected_version"]

    # 3. Random walk with high bar must reject candidates honestly
    rw_bars = generate_regime_bars(count=260, seed=99, regime="random_walk")
    res3 = eng.run_improvement_loop(
        {"symbol": "RND", "bars": rw_bars},
        {"experiment_id": "exp-3", "min_sharpe_improvement": 1.0, "min_dsr": 0.95},
    )
    assert res3["promoted"] is False
    assert res3["rejection_reason"] == "no_candidate_passed_validation_and_stress_gates"

    # Verify HMAC audit chain integrity
    audit = verify_audit_chain(db)
    assert audit["valid"] is True
    assert audit["count"] >= 4


def test_rbac_api_backup_restore_and_risk_kill_switch(tmp_path):
    root = tmp_path / "api_root"
    db = AgentDatabase(root)
    tokens = AuthStore(root).initialize()

    app = create_app(str(root))
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/v1/models").status_code == 401

    viewer_hdr = {"Authorization": f"Bearer {tokens['viewer']}"}
    res_hdr = {"Authorization": f"Bearer {tokens['researcher']}"}
    admin_hdr = {"Authorization": f"Bearer {tokens['admin']}"}

    # Viewer cannot run loop; researcher can run loop but cannot promote/rollback
    bars = generate_regime_bars(count=260, seed=7, regime="predictable_momentum")
    body = {
        "dataset": {"symbol": "MOM", "bars": bars},
        "config": {"experiment_id": "api-exp-1", "min_sharpe_improvement": 0.05, "min_dsr": 0.50},
    }
    assert client.post("/v1/loop/run", headers=viewer_hdr, json=body).status_code == 403
    run_resp = client.post("/v1/loop/run", headers=res_hdr, json=body)
    assert run_resp.status_code == 200
    sel = run_resp.json()
    assert sel["promoted"] is False
    assert sel["acceptance_passed"] is True
    assert client.get("/v1/models", headers=viewer_hdr).json()["active_deployment"] is None

    assert (
        client.post(
            "/v1/promote",
            headers=res_hdr,
            json={"model_id": sel["selected_model"], "version": sel["selected_version"]},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/v1/promote",
            headers=admin_hdr,
            json={"model_id": sel["selected_model"], "version": sel["selected_version"]},
        ).status_code
        == 200
    )
    assert client.get("/v1/experiments/api-exp-1", headers=viewer_hdr).status_code == 200
    assert client.get("/v1/audit/verify", headers=viewer_hdr).json()["valid"] is True

    # Backup and restore round-trip
    bak_dir = tmp_path / "backup"
    bak_info = db.backup(bak_dir)
    assert len(bak_info["db_sha256"]) == 64
    restored = db.restore(bak_dir)
    assert restored["valid"] is True

    # Risk kill-switch on severe drawdown + violation clamping
    limits = RiskLimits(max_leverage=1.0, max_drawdown=0.05, max_daily_turnover=1.0)
    bad_signals = np.array([3.0] * 20)
    crash_rets = np.array([-0.08] * 20)
    risk_res = evaluate_strategy(bad_signals, crash_rets, limits)
    assert risk_res["killed"] is True
    assert risk_res["kill_reason"] == "max_drawdown_breached"
    assert risk_res["risk_violations"] > 0


def test_cli_and_redaction(tmp_path, monkeypatch):
    from self_improving_trading_agent import cli

    root = tmp_path / "cli_agent"
    monkeypatch.setenv("TRADING_AGENT_ROOT", str(root))

    monkeypatch.setattr(sys, "argv", ["trading-agent", "init"])
    cli.main()

    data_file = tmp_path / "bars.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["trading-agent", "generate-data", "--out", str(data_file), "--count", "140"],
    )
    cli.main()
    ds = json.loads(data_file.read_text())
    assert len(ds["bars"]) == 140

    req_file = tmp_path / "req.json"
    req_file.write_text(
        json.dumps(
            {
                "dataset": ds,
                "config": {
                    "experiment_id": "cli-exp",
                    "min_sharpe_improvement": 0.01,
                    "min_dsr": 0.1,
                },
            }
        )
    )
    monkeypatch.setattr(sys, "argv", ["trading-agent", "run-loop", "--file", str(req_file)])
    cli.main()
    monkeypatch.setattr(sys, "argv", ["trading-agent", "models"])
    cli.main()
    monkeypatch.setattr(sys, "argv", ["trading-agent", "audit"])
    cli.main()

    bak_dir = tmp_path / "cli_bak"
    monkeypatch.setattr(sys, "argv", ["trading-agent", "backup", "--out", str(bak_dir)])
    cli.main()
    monkeypatch.setattr(sys, "argv", ["trading-agent", "restore", "--file", str(bak_dir)])
    cli.main()

    assert "Bearer ***" in redact_secrets("Authorization: Bearer secret123")
