"""Tests for multi-asset portfolio optimization, CPCV/PBO, walk-forward, temporal attention, L2 microstructure, local PIT adapters, WAL storage, API, and CLI."""

from __future__ import annotations

import csv
import json
import sqlite3
import subprocess
import sys
from contextlib import closing

import numpy as np
import pytest
from fastapi.testclient import TestClient

from self_improving_trading_agent import cli
from self_improving_trading_agent.adapters import (
    CSVBarAdapter,
    JSONBarAdapter,
    SQLiteBarAdapter,
)
from self_improving_trading_agent.api import create_app
from self_improving_trading_agent.artifacts import SCHEMA_V2, predict_artifact
from self_improving_trading_agent.cv import combinatorial_purged_cv, rolling_walk_forward
from self_improving_trading_agent.dashboard import get_dashboard_html
from self_improving_trading_agent.data import (
    FEATURE_NAMES_V2,
    CausalMarketDataset,
    generate_regime_bars,
)
from self_improving_trading_agent.loop import TradingAgentEngine, _train_and_predict
from self_improving_trading_agent.portfolio import (
    align_universe_bars,
    evaluate_portfolio,
    neutralize_weights,
    optimize_portfolio_weights,
    shrunk_covariance,
)
from self_improving_trading_agent.security import (
    AgentDatabase,
    AgentError,
    AuthStore,
    StorageBackend,
    safe_resolve_data_path,
)
from self_improving_trading_agent.simulator import (
    RiskLimits,
    build_synthetic_l2_book,
    evaluate_strategy,
    simulate_l2_execution,
)


def test_cpcv_pbo_and_rolling_walk_forward():
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(140, 4))
    y = 0.008 * x[:, 0] + rng.normal(0.0, 0.004, size=140)

    # Multi-candidate CPCV mode (true PBO computation)
    def multi_fn(x_tr, y_tr, x_te, y_te):
        is_s = [float(np.mean(x_tr[:, j] * y_tr)) * 100.0 for j in range(3)]
        oos_s = [float(np.mean(x_te[:, j] * y_te)) * 100.0 for j in range(3)]
        return {"is_sharpes": is_s, "oos_sharpes": oos_s}

    cpcv_multi = combinatorial_purged_cv(
        x, y, multi_fn, n_splits=5, n_test_groups=2, purge_bars=2, embargo_bars=2
    )
    assert cpcv_multi["n_combinations"] == 10
    assert 0.0 <= cpcv_multi["pbo"] <= 1.0
    assert 0.0 <= cpcv_multi["positive_combination_ratio"] <= 1.0

    # Single-config CPCV mode
    cpcv_single = combinatorial_purged_cv(
        x,
        y,
        lambda xtr, ytr, xte, yte: {"sharpe": float(np.mean(np.sign(xte[:, 0]) * yte) * 150.0)},
        n_splits=4,
        n_test_groups=1,
        purge_bars=1,
        embargo_bars=1,
    )
    assert cpcv_single["n_combinations"] == 4
    assert cpcv_single["mean_oos_sharpe"] > 0.0

    with pytest.raises(AgentError):
        combinatorial_purged_cv(x, y, multi_fn, n_splits=1)
    with pytest.raises(AgentError):
        combinatorial_purged_cv(x, y, multi_fn, n_splits=4, n_test_groups=4)
    with pytest.raises(AgentError):
        combinatorial_purged_cv(x[:3], y[:3], multi_fn, n_splits=4, n_test_groups=1)

    # Expanding and rolling walk-forward
    def wf_fn(x_tr, y_tr, x_te):
        beta = np.linalg.lstsq(x_tr, y_tr, rcond=None)[0]
        return np.tanh(x_te @ beta * 50.0)

    wf_exp = rolling_walk_forward(
        x,
        y,
        wf_fn,
        train_window=60,
        test_window=20,
        expanding=True,
        limits=RiskLimits(cost_bps=1.0),
    )
    wf_roll = rolling_walk_forward(x, y, wf_fn, train_window=60, test_window=20, expanding=False)
    assert wf_exp["windows"] == 4
    assert wf_roll["windows"] == 4
    assert len(wf_exp["window_sharpes"]) == 4
    assert np.isfinite(wf_exp["stitched_sharpe"])
    assert 0.0 <= wf_exp["stitched_max_drawdown"] <= 1.0

    with pytest.raises(AgentError):
        rolling_walk_forward(x[:20], y[:20], wf_fn, train_window=15, test_window=10)
    with pytest.raises(AgentError):
        rolling_walk_forward(x, y, lambda *a: np.zeros(1), train_window=60, test_window=20)


def test_multi_asset_portfolio_alignment_neutralization_and_evaluation():
    b_a = generate_regime_bars(count=120, seed=11, regime="predictable_momentum")
    b_b = generate_regime_bars(count=120, seed=21, regime="mean_reverting")
    b_c = generate_regime_bars(count=120, seed=31, regime="volatility_clustering")
    universe = {"AAA": b_a, "BBB": b_b, "CCC": b_c}

    aligned = align_universe_bars(universe)
    assert aligned["symbols"] == ["AAA", "BBB", "CCC"]
    assert aligned["closes"].shape == (120, 3)
    assert aligned["returns"].shape == (119, 3)

    cov = shrunk_covariance(aligned["returns"], shrinkage=0.25)
    assert cov.shape == (3, 3)
    assert np.all(np.linalg.eigvalsh(cov) >= -1e-12)

    raw_w = np.array([0.5, 0.2, -0.1])
    beta = np.array([1.0, 0.8, 1.2])
    neut = neutralize_weights(raw_w, market_neutral=True, factor_exposures=beta)
    assert abs(float(np.sum(neut))) < 1e-8
    assert abs(float(neut @ beta)) < 1e-8

    opt = optimize_portfolio_weights(
        np.array([0.8, -0.3, -0.5]),
        aligned["returns"][:60],
        prev_weights=np.zeros(3),
        max_leverage=1.0,
        max_asset_weight=0.4,
        market_neutral=True,
        factor_exposures=beta,
    )
    assert opt["gross_leverage"] <= 1.0 + 1e-6
    assert abs(opt["net_exposure"]) < 1e-6
    assert all(abs(w) <= 0.4 + 1e-6 for w in opt["weights"])

    signals = {
        "AAA": [0.5 if i % 2 == 0 else 0.3 for i in range(120)],
        "BBB": [-0.4 for _ in range(120)],
        "CCC": [0.1 for _ in range(120)],
    }
    res = evaluate_portfolio(
        universe,
        signals,
        lookback=30,
        max_leverage=1.0,
        max_asset_weight=0.45,
        market_neutral=True,
    )
    assert res["symbols"] == ["AAA", "BBB", "CCC"]
    assert res["steps"] == 89
    assert abs(res["avg_net_exposure"]) < 1e-5
    assert res["avg_gross_leverage"] <= 1.0 + 1e-5
    assert set(res["final_weights"]) == {"AAA", "BBB", "CCC"}
    assert len(res["equity_curve"]) == 89

    # Drawdown kill switch test on multi-asset portfolio
    crash_bars = generate_regime_bars(count=80, seed=5, regime="flash_crash")
    res_kill = evaluate_portfolio(
        {"AAA": crash_bars, "BBB": b_b[:80]},
        {"AAA": [1.0] * 80, "BBB": [-1.0] * 80},
        lookback=15,
        max_drawdown=0.02,
        max_asset_weight=0.5,
    )
    assert res_kill["killed"] is True
    assert res_kill["kill_reason"] == "max_drawdown_breached"

    with pytest.raises(AgentError):
        align_universe_bars({"ONLY_ONE": b_a})


def test_local_pit_historical_adapters_and_safety(tmp_path):
    bars = generate_regime_bars(count=45, seed=7, regime="predictable_momentum")

    # 1. CSV adapter (with symbol filtering & late-data alignment)
    csv_path = tmp_path / "bars.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "symbol",
                "timestamp",
                "available_at",
                "open",
                "high",
                "low",
                "close",
                "volume",
            ],
        )
        writer.writeheader()
        for idx, b in enumerate(bars):
            avail = bars[idx + 1]["timestamp"] if idx == 5 else b["available_at"]
            writer.writerow({"symbol": "MOM", **b, "available_at": avail})
        writer.writerow({"symbol": "OTHER", **bars[0]})

    with pytest.raises(AgentError, match="unavailable"):
        CSVBarAdapter(csv_path, symbol="MOM", align_late=False).load_bars()
    csv_bars = CSVBarAdapter(csv_path, symbol="MOM", align_late=True).load_bars()
    assert len(csv_bars) == 44
    assert all(b["available_at"] <= b["timestamp"] for b in csv_bars)

    # 2. JSON & JSONL adapters
    json_path = tmp_path / "bars.json"
    json_path.write_text(json.dumps({"symbol": "MOM", "bars": bars}), encoding="utf-8")
    assert len(JSONBarAdapter(json_path, symbol="MOM").load_bars()) == 45

    jsonl_path = tmp_path / "bars.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(b) for b in bars), encoding="utf-8")
    assert len(JSONBarAdapter(jsonl_path).load_bars()) == 45

    # 3. SQLite read-only adapter
    sq_path = tmp_path / "hist.sqlite"
    with closing(sqlite3.connect(sq_path)) as conn, conn:
        conn.execute(
            "CREATE TABLE market_bars (symbol TEXT, timestamp TEXT, available_at TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)"
        )
        for b in bars:
            conn.execute(
                "INSERT INTO market_bars VALUES (?,?,?,?,?,?,?,?)",
                (
                    "MOM",
                    b["timestamp"],
                    b["available_at"],
                    b["open"],
                    b["high"],
                    b["low"],
                    b["close"],
                    b["volume"],
                ),
            )
        conn.commit()
    assert len(SQLiteBarAdapter(sq_path, symbol="MOM").load_bars()) == 45

    # Symlink rejection
    sym_csv = tmp_path / "link.csv"
    sym_csv.symlink_to(csv_path)
    with pytest.raises(AgentError, match="Symlink"):
        CSVBarAdapter(sym_csv).load_bars()
    with pytest.raises(AgentError, match="Invalid table"):
        SQLiteBarAdapter(sq_path, table="bad;table")


def test_temporal_attention_reload_and_l2_microstructure(tmp_path):
    bars = generate_regime_bars(count=200, seed=7, regime="predictable_momentum")
    sp = CausalMarketDataset(
        symbol="MOM", bars=bars, feature_version="v2"
    ).build_features_and_splits()
    ta = _train_and_predict(
        "temporal_attention",
        sp["x_train"],
        sp["y_train"],
        sp["x_val"],
        sp["x_holdout"],
        42,
    )
    art = {
        "schema": SCHEMA_V2,
        "feature_version": "v2",
        "feature_names": FEATURE_NAMES_V2,
        **{k: ta[k] for k in ("framework", "weights", "mean", "scale", "gain")},
    }
    np.testing.assert_allclose(
        predict_artifact(art, sp["x_holdout"]), ta["holdout_signals"], atol=1e-5
    )

    # Fresh-process reload check
    probe = tmp_path / "ta_probe.json"
    probe.write_text(json.dumps({"artifact": art, "rows": sp["x_holdout"].tolist()}))
    code = (
        "import json, sys; from self_improving_trading_agent.artifacts import predict_artifact; "
        "d = json.load(open(sys.argv[1])); "
        "print(json.dumps(predict_artifact(d['artifact'], d['rows']).tolist()))"
    )
    out = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code, str(probe)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    np.testing.assert_allclose(json.loads(out.stdout), ta["holdout_signals"], atol=1e-5)

    # Synthetic L2 book + execution
    book = build_synthetic_l2_book(100.0, bar_volume=10_000.0, spread_bps=4.0, levels=5)
    assert len(book["bids"]) == 5 and len(book["asks"]) == 5
    fill = simulate_l2_execution(0.5, book, reference_notional=100_000.0)
    assert fill["vwap_price"] > 100.0
    assert fill["slippage_bps"] > 0.0
    assert fill["levels_consumed"] >= 1
    assert simulate_l2_execution(0.0, book)["slippage_bps"] == 0.0

    sigs = np.full(40, 0.5)
    rets = np.full(40, 0.001)
    vols = np.full(40, 5_000.0)
    m_base = evaluate_strategy(sigs, rets, RiskLimits(use_l2_microstructure=False), volumes=vols)
    m_l2 = evaluate_strategy(sigs, rets, RiskLimits(use_l2_microstructure=True), volumes=vols)
    assert m_l2["total_cost_drag"] > m_base["total_cost_drag"]
    assert m_l2["avg_l2_slippage_bps"] > 0.0


def test_loop_cpcv_walk_forward_and_security_wal_routes_cli(tmp_path, monkeypatch):
    root = tmp_path / "inst_root"
    db = AgentDatabase(root)
    data_dir = root / "datasets"
    data_dir.mkdir(mode=0o700, exist_ok=True)
    assert isinstance(db, StorageBackend)
    with db.transaction() as conn:
        jm = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(jm).lower() == "wal"

    # safe_resolve_data_path checks
    good_json = data_dir / "mom.json"
    bars = generate_regime_bars(count=220, seed=7, regime="predictable_momentum")
    good_json.write_text(json.dumps({"symbol": "MOM", "bars": bars}), encoding="utf-8")
    assert safe_resolve_data_path("mom.json", data_dir) == good_json.resolve()
    with pytest.raises(AgentError):
        safe_resolve_data_path("../secret.json", data_dir)

    # Loop with enable_cpcv=True + run_walk_forward
    eng = TradingAgentEngine(db)
    cpcv_res = eng.run_improvement_loop(
        {"symbol": "MOM", "bars": bars},
        {
            "experiment_id": "inst-cpcv-1",
            "feature_version": "v2",
            "candidate_families": ["ridge_alpha", "temporal_attention"],
            "enable_cpcv": True,
            "max_pbo": 1.0,
            "min_sharpe_improvement": 0.01,
            "min_dsr": 0.1,
        },
    )
    assert "cpcv_metrics" in cpcv_res["trials"][0]
    wf_res = eng.run_walk_forward(
        {"symbol": "MOM", "bars": bars},
        {"experiment_id": "inst-wf-1", "feature_version": "v2"},
        train_window=60,
        test_window=20,
        model_kind="ridge_alpha",
    )
    assert wf_res["windows"] >= 2

    # API routes for portfolio, cpcv, walk-forward, adapters
    tokens = AuthStore(root).initialize()
    app = create_app(str(root))
    client = TestClient(app)
    res_hdr = {"Authorization": f"Bearer {tokens['researcher']}"}
    viewer_hdr = {"Authorization": f"Bearer {tokens['viewer']}"}

    assert (
        client.post(
            "/v1/adapters/load",
            headers=viewer_hdr,
            json={"adapter": "json", "path": "mom.json", "symbol": "MOM"},
        ).json()["count"]
        == 220
    )
    assert (
        client.post(
            "/v1/adapters/load", headers=viewer_hdr, json={"adapter": "json", "path": "../mom.json"}
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/v1/cv/cpcv", headers=res_hdr, json={"dataset": {"symbol": "MOM", "bars": bars[:160]}}
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/v1/cv/walk-forward",
            headers=res_hdr,
            json={"dataset": {"symbol": "MOM", "bars": bars[:160]}},
        ).status_code
        == 200
    )

    b2 = generate_regime_bars(count=220, seed=21, regime="mean_reverting")
    port_resp = client.post(
        "/v1/portfolio/evaluate",
        headers=res_hdr,
        json={
            "universe_bars": {"MOM": bars[:100], "MR": b2[:100]},
            "signals_by_symbol": {"MOM": [0.4] * 100, "MR": [-0.4] * 100},
            "lookback": 20,
        },
    )
    assert port_resp.status_code == 200
    assert port_resp.json()["steps"] == 79

    # Dashboard includes section-portfolio & zero-CDN check still holds
    html = get_dashboard_html()
    assert "section-portfolio" in html

    # CLI subcommands: ingest, cpcv, walk-forward, portfolio-eval
    monkeypatch.setenv("TRADING_AGENT_ROOT", str(root))
    ds_file = data_dir / "ds.json"
    ds_file.write_text(
        json.dumps(
            {
                "dataset": {"symbol": "MOM", "bars": bars[:160]},
                "config": {"experiment_id": "cli-wf"},
            }
        ),
        encoding="utf-8",
    )
    port_file = data_dir / "port.json"
    port_file.write_text(
        json.dumps(
            {
                "universe_bars": {"MOM": bars[:100], "MR": b2[:100]},
                "signals_by_symbol": {"MOM": [0.4] * 100, "MR": [-0.4] * 100},
                "lookback": 20,
            }
        ),
        encoding="utf-8",
    )

    tok_file = root / "tokens.json"
    for argv in (
        ["trading-agent", "init", "--write-tokens", str(tok_file)],
        [
            "trading-agent",
            "ingest",
            "--adapter",
            "json",
            "--file",
            str(good_json),
            "--symbol",
            "MOM",
        ],
        ["trading-agent", "cpcv", "--file", str(ds_file)],
        ["trading-agent", "walk-forward", "--file", str(ds_file)],
        ["trading-agent", "portfolio-eval", "--file", str(port_file)],
    ):
        monkeypatch.setattr(sys, "argv", argv)
        cli.main()
    saved_tokens = json.loads(tok_file.read_text(encoding="utf-8"))
    assert set(saved_tokens) == {"admin", "researcher", "viewer"}
    assert (tok_file.stat().st_mode & 0o077) == 0
