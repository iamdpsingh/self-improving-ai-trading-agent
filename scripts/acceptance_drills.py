"""Standalone operational, model-quality, and failure-recovery acceptance drills for Project 81."""

from __future__ import annotations

import copy
import json
import tempfile
import time

from fastapi.testclient import TestClient

from self_improving_trading_agent.adapters import JSONBarAdapter
from self_improving_trading_agent.api import create_app
from self_improving_trading_agent.data import CausalMarketDataset, generate_regime_bars
from self_improving_trading_agent.loop import TradingAgentEngine
from self_improving_trading_agent.paper import PaperTradingManager
from self_improving_trading_agent.portfolio import evaluate_portfolio
from self_improving_trading_agent.security import (
    AgentDatabase,
    AgentError,
    AuthStore,
    verify_audit_chain,
)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, round((pct / 100.0) * (len(sorted_vals) - 1))))
    return float(sorted_vals[idx])


def main() -> None:
    report: dict = {"component_id": 81, "drills": {}}

    with tempfile.TemporaryDirectory() as tmp:
        root = f"{tmp}/agent"
        db = AgentDatabase(root)
        tokens = AuthStore(root).initialize()
        eng = TradingAgentEngine(db)
        mgr = PaperTradingManager(db, eng)

        # 1. Multi-round improvement drill (v2 features, max_rounds=2)
        mom_bars = generate_regime_bars(count=260, seed=7, regime="predictable_momentum")
        t_loop0 = time.perf_counter()
        multi_res = eng.run_improvement_loop(
            {"symbol": "MOM", "bars": mom_bars},
            {
                "experiment_id": "drill-multi-v2",
                "feature_version": "v2",
                "max_rounds": 2,
                "min_sharpe_improvement": 0.01,
                "min_dsr": 0.10,
                "idempotency_key": "drill-idem-1",
            },
        )
        loop_elapsed = time.perf_counter() - t_loop0
        assert multi_res["promoted"] is True
        assert multi_res["rounds_executed"] >= 2
        assert multi_res["total_trials"] > 4
        report["drills"]["multi_round_improvement"] = {
            "passed": True,
            "rounds_executed": multi_res["rounds_executed"],
            "total_trials": multi_res["total_trials"],
            "selected_model": multi_res["selected_model"],
            "elapsed_s": round(loop_elapsed, 3),
        }

        # 2. Holdout reuse block drill
        holdout_blocked = False
        try:
            eng.run_improvement_loop(
                {"symbol": "MOM", "bars": mom_bars},
                {"experiment_id": "drill-holdout-reuse"},
            )
        except AgentError:
            holdout_blocked = True
        assert holdout_blocked is True
        report["drills"]["holdout_reuse_block"] = {"passed": True}

        # 3. Failed adaptation rejection drill (pure random walk)
        rw_bars = generate_regime_bars(count=240, seed=99, regime="random_walk")
        rej_res = eng.run_improvement_loop(
            {"symbol": "RND", "bars": rw_bars},
            {"experiment_id": "drill-rw-reject", "min_sharpe_improvement": 1.0, "min_dsr": 0.95},
        )
        assert rej_res["promoted"] is False
        assert rej_res["rejection_reason"] == "no_candidate_passed_validation_and_stress_gates"
        report["drills"]["failed_adaptation_rejection"] = {
            "passed": True,
            "rejection_reason": rej_res["rejection_reason"],
        }

        # Deploy a second model (mean-reverting) so auto-rollback has a prior deployment target
        mr_bars = generate_regime_bars(count=260, seed=21, regime="mean_reverting")
        mr_res = eng.run_improvement_loop(
            {"symbol": "MR", "bars": mr_bars},
            {
                "experiment_id": "drill-mr-v2",
                "feature_version": "v2",
                "min_sharpe_improvement": 0.01,
                "min_dsr": 0.10,
            },
        )
        assert mr_res["promoted"] is True

        # 4. Measured latency (p50/p95) & throughput (bars/sec) under API & paper workloads
        app = create_app(root)
        client = TestClient(app)
        viewer_hdr = {"Authorization": f"Bearer {tokens['viewer']}"}
        x_v2 = CausalMarketDataset(
            symbol="MOM", bars=mom_bars, feature_version="v2"
        ).build_features_and_splits()["x_holdout"]
        latencies_ms: list[float] = []
        for _ in range(20):
            t0 = time.perf_counter()
            r = client.post(
                "/v1/predict",
                headers=viewer_hdr,
                json={
                    "model_id": multi_res["selected_model"],
                    "version": multi_res["selected_version"],
                    "rows": x_v2[:10].tolist(),
                },
            )
            assert r.status_code == 200
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        lat_sorted = sorted(latencies_ms)
        p50_ms = round(_percentile(lat_sorted, 50.0), 3)
        p95_ms = round(_percentile(lat_sorted, 95.0), 3)

        # 5. Paper trading throughput + restart/replay idempotency
        mgr.create_session(
            "drill-paper-idem",
            multi_res["selected_model"],
            multi_res["selected_version"],
            risk_limits={"max_leverage": 1.0, "max_drawdown": 0.50},
            auto_rollback_drawdown=0.40,
        )
        feed_bars = mom_bars[-60:]
        tp0 = time.perf_counter()
        step1 = mgr.step_session("drill-paper-idem", feed_bars[:40])
        tp_elapsed = max(time.perf_counter() - tp0, 1e-6)
        bars_per_sec = round(step1["processed_count"] / tp_elapsed, 2)

        # Simulated process restart & replay of overlapping bars
        mgr_restarted = PaperTradingManager(
            AgentDatabase(root), TradingAgentEngine(AgentDatabase(root))
        )
        replay = mgr_restarted.step_session("drill-paper-idem", feed_bars[20:40])
        assert replay["processed_count"] == 0
        assert replay["skipped_count"] == 20
        assert abs(replay["equity"] - step1["equity"]) < 1e-9
        assert len(mgr_restarted.get_orders("drill-paper-idem")["orders"]) == 40
        report["drills"]["latency_and_throughput"] = {
            "passed": True,
            "predict_p50_ms": p50_ms,
            "predict_p95_ms": p95_ms,
            "paper_bars_per_sec": bars_per_sec,
        }
        report["drills"]["paper_restart_replay_idempotency"] = {
            "passed": True,
            "replayed_skipped": replay["skipped_count"],
            "equity_preserved": round(replay["equity"], 4),
        }

        # 6. Provider outage / stale-bar circuit breaker drill
        mgr_restarted.create_session(
            "drill-outage",
            mr_res["selected_model"],
            mr_res["selected_version"],
            max_stale_seconds=3600 * 24,
        )
        mgr_restarted.step_session("drill-outage", [mr_bars[0]])
        outage = mgr_restarted.step_session("drill-outage", [mr_bars[10]])
        assert outage["halted"] is True
        assert outage["halt_reason"] == "stale_market_data_outage"
        report["drills"]["provider_outage_halt"] = {
            "passed": True,
            "halt_reason": outage["halt_reason"],
        }

        # 7. Session-scoped drawdown halt preserves deployment authority
        mgr_restarted.create_session(
            "drill-auto-rb",
            mr_res["selected_model"],
            mr_res["selected_version"],
            risk_limits={"max_leverage": 1.0, "max_drawdown": 0.40},
            auto_rollback_drawdown=0.05,
        )
        rb_res = None
        for idx in range(2, 30):
            s = mgr_restarted.step_session("drill-auto-rb", [mr_bars[idx]])
            if abs(s["position"]) > 0.05:
                shock = copy.deepcopy(mr_bars[idx + 1])
                prev_c = mr_bars[idx]["close"]
                shock_c = round(prev_c * (0.25 if s["position"] > 0 else 4.0), 6)
                shock["open"] = prev_c
                shock["close"] = shock_c
                shock["high"] = max(prev_c, shock_c)
                shock["low"] = min(prev_c, shock_c)
                rb_res = mgr_restarted.step_session("drill-auto-rb", [shock])
                break
        assert rb_res is not None
        assert rb_res["rollback_triggered"] is False
        assert rb_res["halted"] is True
        assert rb_res["rollback_result"] is None
        active = eng.list_models()["active_deployment"]
        assert active["model_id"] == mr_res["selected_model"]
        assert active["version"] == mr_res["selected_version"]
        report["drills"]["session_drawdown_halt"] = {
            "passed": True,
            "unchanged_active_model": active["model_id"],
            "unchanged_active_version": active["version"],
        }

        # 8. Backup & restore drill
        bak_dir = f"{tmp}/backup"
        bak_info = db.backup(bak_dir)
        with db.transaction() as conn:
            db.append_audit(conn, actor="drill", action="post_backup_mutation", detail={})
        pre_count = verify_audit_chain(db)["count"]
        restored = db.restore(bak_dir)
        assert restored["valid"] is True
        assert restored["count"] == pre_count - 1
        report["drills"]["backup_restore"] = {
            "passed": True,
            "db_sha256_prefix": bak_info["db_sha256"][:16],
            "restored_audit_count": restored["count"],
        }

        # 9. HMAC audit chain verification drill
        audit = verify_audit_chain(db)
        assert audit["valid"] is True
        assert audit["count"] >= 5
        report["drills"]["hmac_audit_verification"] = {
            "passed": True,
            "valid": audit["valid"],
            "event_count": audit["count"],
        }

        # 10. Multi-asset portfolio, CPCV/PBO, walk-forward, and local PIT adapter drill
        from pathlib import Path

        hist_path = Path(tmp) / "hist_mom.json"
        hist_path.write_text(json.dumps({"symbol": "MOM", "bars": mom_bars}), encoding="utf-8")
        loaded_bars = JSONBarAdapter(hist_path, symbol="MOM").load_bars()
        assert len(loaded_bars) == len(mom_bars)

        wf_res = eng.run_walk_forward(
            {"symbol": "MOM", "bars": loaded_bars},
            {"experiment_id": "drill-wf", "feature_version": "v2"},
            train_window=60,
            test_window=20,
            model_kind="ridge_alpha",
        )
        assert wf_res["windows"] >= 2

        port_res = evaluate_portfolio(
            {"MOM": loaded_bars[:120], "MR": mr_bars[:120]},
            {"MOM": [0.5] * 120, "MR": [-0.5] * 120},
            lookback=30,
            market_neutral=True,
        )
        assert abs(port_res["avg_net_exposure"]) < 1e-5
        report["drills"]["institutional_portfolio_and_walk_forward"] = {
            "passed": True,
            "wf_windows": wf_res["windows"],
            "wf_stitched_sharpe": round(wf_res["stitched_sharpe"], 4),
            "portfolio_steps": port_res["steps"],
            "portfolio_sharpe": round(port_res["sharpe"], 4),
        }

    print(json.dumps(report, indent=2, sort_keys=True))
    print("PASS: Project 81 operational, quality, and failure-recovery acceptance drills")


if __name__ == "__main__":
    main()
