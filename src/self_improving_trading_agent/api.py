"""Authenticated FastAPI service for Self-Improving AI Trading Agent."""

import json
import logging
import re
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sklearn.linear_model import ElasticNet, Ridge
from starlette.middleware.body_limit import RequestBodyLimitMiddleware

from .adapters import CSVBarAdapter, JSONBarAdapter, SQLiteBarAdapter
from .cv import combinatorial_purged_cv
from .data import CausalMarketDataset
from .ledger import load_ledger_json, reconcile_ledger
from .loop import TradingAgentEngine
from .paper import PaperTradingManager
from .portfolio import evaluate_portfolio
from .security import (
    AgentDatabase,
    AgentError,
    AuthStore,
    redact_secrets,
    safe_resolve_data_path,
    sanitize_identifier,
    sanitize_text,
    verify_audit_chain,
)
from .simulator import RiskLimits, evaluate_strategy

logger = logging.getLogger(__name__)


class PromoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    model_id: str
    version: int = Field(ge=1)
    reason: str = "manual_promotion"


class RollbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    reason: str = "operator_rollback"


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    model_id: str
    version: int = Field(ge=1)
    rows: list[list[float]] = Field(min_length=1, max_length=20_000)


class PaperSessionCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    session_id: str | None = None
    model_id: str
    version: int = Field(ge=1)
    initial_capital: float = Field(default=100_000.0, gt=0.0)
    auto_rollback_drawdown: float = Field(default=0.15, gt=0.01, le=0.95)
    max_stale_seconds: int = Field(default=86400 * 7, ge=60)
    risk_limits: dict | None = None


class PaperStepRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    bars: list[dict] = Field(min_length=1, max_length=20_000)


class PortfolioEvaluateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    universe_bars: dict[str, list[dict]] = Field(min_length=2, max_length=50)
    signals_by_symbol: dict[str, list[float]] = Field(min_length=2, max_length=50)
    lookback: int = Field(default=40, ge=5, le=252)
    max_leverage: float = Field(default=1.0, gt=0.0, le=5.0)
    max_asset_weight: float = Field(default=0.35, gt=0.0, le=1.0)
    max_drawdown: float = Field(default=0.25, gt=0.01, le=0.95)
    cost_bps: float = Field(default=2.0, ge=0.0, le=100.0)
    impact_bps: float = Field(default=1.0, ge=0.0, le=100.0)
    risk_aversion: float = Field(default=2.0, gt=0.0, le=50.0)
    turnover_penalty: float = Field(default=0.002, ge=0.0, le=1.0)
    market_neutral: bool = True


class CPCVRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    dataset: dict
    n_splits: int = Field(default=6, ge=3, le=12)
    n_test_groups: int = Field(default=2, ge=1, le=6)
    purge_bars: int = Field(default=2, ge=0, le=20)
    embargo_bars: int = Field(default=2, ge=0, le=20)
    feature_version: Literal["v1", "v2"] | None = None
    model_kind: Literal["ridge", "elastic_net", "both"] = "both"
    risk_limits: dict | None = None


class WalkForwardRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    dataset: dict
    config: dict = Field(default_factory=lambda: {"experiment_id": "walk-forward"})
    train_window: int = Field(default=80, ge=20, le=5000)
    test_window: int = Field(default=20, ge=5, le=1000)
    expanding: bool = True
    model_kind: str = "ridge_alpha"


class AdapterLoadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    adapter: Literal["csv", "json", "sqlite"]
    path: str = Field(min_length=1, max_length=512)
    symbol: str | None = None
    table: str = "market_bars"
    align_late: bool = False


def _safe_sharpe(signals: np.ndarray, returns: np.ndarray, limits: RiskLimits) -> float:
    if len(signals) >= 10:
        return float(evaluate_strategy(signals, returns, limits)["sharpe"])
    pnl = np.asarray(signals, dtype=float) * np.asarray(returns, dtype=float)
    std = float(np.std(pnl, ddof=1)) if len(pnl) > 1 else 0.0
    return float((np.mean(pnl) / std) * np.sqrt(252.0)) if std > 1e-12 else 0.0


def run_cpcv_report(
    dataset_data: dict,
    *,
    n_splits: int = 6,
    n_test_groups: int = 2,
    purge_bars: int = 2,
    embargo_bars: int = 2,
    feature_version: str | None = None,
    model_kind: Literal["ridge", "elastic_net", "both"] = "both",
    risk_limits: RiskLimits | None = None,
) -> dict:
    """Run Combinatorial Purged CV on CausalMarketDataset using Ridge/ElasticNet candidates."""
    if n_test_groups >= n_splits:
        raise AgentError("n_test_groups must be smaller than n_splits")
    if not isinstance(dataset_data, dict):
        raise AgentError("Dataset must be a JSON object")

    ds_payload = dict(dataset_data)
    if feature_version is not None and "feature_version" in CausalMarketDataset.model_fields:
        ds_payload["feature_version"] = feature_version
    try:
        dataset = CausalMarketDataset.model_validate(ds_payload)
    except ValidationError as exc:
        raise AgentError("Invalid dataset for CPCV") from exc

    splits = dataset.build_features_and_splits()
    x_cv = np.vstack([splits["x_train"], splits["x_val"]])
    y_cv = np.concatenate([splits["y_train"], splits["y_val"]])
    limits = risk_limits or RiskLimits()

    candidates: list[tuple[str, str, dict]] = []
    if model_kind in ("ridge", "both"):
        candidates.extend(
            [
                ("ridge_a0.5", "ridge", {"alpha": 0.5}),
                ("ridge_a2.0", "ridge", {"alpha": 2.0}),
                ("ridge_a10.0", "ridge", {"alpha": 10.0}),
            ]
        )
    if model_kind in ("elastic_net", "both"):
        candidates.extend(
            [
                ("enet_a0.002", "elastic_net", {"alpha": 0.002, "l1_ratio": 0.5}),
                ("enet_a0.01", "elastic_net", {"alpha": 0.01, "l1_ratio": 0.7}),
            ]
        )

    def _train_eval(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray) -> dict:
        mean = np.mean(x_tr, axis=0)
        std = np.std(x_tr, axis=0)
        scale = np.where(std > 1e-12, std, 1.0)
        x_tr_s = (x_tr - mean) / scale
        x_te_s = (x_te - mean) / scale
        is_sharpes: list[float] = []
        oos_sharpes: list[float] = []
        for _, kind, params in candidates:
            if kind == "ridge":
                model = Ridge(alpha=float(params["alpha"])).fit(x_tr_s, y_tr)
            else:
                model = ElasticNet(
                    alpha=float(params["alpha"]),
                    l1_ratio=float(params["l1_ratio"]),
                    max_iter=2000,
                    random_state=42,
                ).fit(x_tr_s, y_tr)
            tr_pred = model.predict(x_tr_s)
            gain = 1.0 / max(float(np.std(tr_pred)), 1e-4)
            sig_tr = np.tanh(tr_pred * gain)
            sig_te = np.tanh(model.predict(x_te_s) * gain)
            is_sharpes.append(_safe_sharpe(sig_tr, y_tr, limits))
            oos_sharpes.append(_safe_sharpe(sig_te, y_te, limits))
        return {"is_sharpes": is_sharpes, "oos_sharpes": oos_sharpes}

    report = combinatorial_purged_cv(
        x_cv,
        y_cv,
        _train_eval,
        n_splits=n_splits,
        n_test_groups=n_test_groups,
        purge_bars=purge_bars,
        embargo_bars=embargo_bars,
    )
    return {
        "symbol": dataset.symbol,
        "feature_version": splits.get("feature_version", "v1"),
        "model_kind": model_kind,
        "candidates_evaluated": [name for name, _, _ in candidates],
        "samples": int(len(y_cv)),
        **report,
    }


def create_app(
    root: str = ".local/trading_agent", *, allowed_data_dir: str | Path | None = None
) -> FastAPI:
    db = AgentDatabase(root)
    auth = AuthStore(root)
    engine = TradingAgentEngine(db)
    data_root = (
        Path(allowed_data_dir) if allowed_data_dir is not None else (Path(root) / "datasets")
    )
    if not data_root.is_symlink():
        data_root.mkdir(parents=True, mode=0o700, exist_ok=True)
    paper = PaperTradingManager(db, engine)
    app = FastAPI(title="Self-Improving AI Trading Agent", version="0.4.0")
    app.add_middleware(RequestBodyLimitMiddleware, max_body_size=2_000_000)

    def require(request: Request, perm: str) -> str:
        header = request.headers.get("authorization", "")
        try:
            return auth.authenticate(header, perm)
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except AgentError as exc:
            raise HTTPException(401, str(exc), headers={"WWW-Authenticate": "Bearer"}) from exc

    def require_paper():
        return paper

    @app.middleware("http")
    async def telemetry_middleware(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        if request.url.path.startswith("/v1/"):
            response.headers["Cache-Control"] = "private, no-store"
            response.headers["X-Content-Type-Options"] = "nosniff"
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            try:
                db.record_telemetry(
                    request.url.path,
                    elapsed_ms,
                    response.status_code,
                    {"method": request.method},
                )
            except (AgentError, sqlite3.Error) as exc:
                logger.debug("Telemetry write skipped: %s", exc)
        return response

    @app.exception_handler(RequestValidationError)
    async def handle_schema_error(request: Request, exc: RequestValidationError):
        # Do not echo private payloads or nonfinite values that cannot serialize as JSON.
        return JSONResponse(
            {"detail": "Invalid request data; check schema and finite values"}, status_code=422
        )

    @app.exception_handler(AgentError)
    async def handle_agent_error(request: Request, exc: AgentError):
        return JSONResponse({"detail": redact_secrets(str(exc))}, status_code=400)

    @app.get("/", response_class=HTMLResponse)
    def dashboard():
        try:
            from .dashboard import get_dashboard_html
        except ImportError as exc:  # pragma: no cover - optional before module merge
            raise HTTPException(503, "Dashboard module unavailable") from exc
        return HTMLResponse(
            content=get_dashboard_html(),
            headers={
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "no-referrer",
                "Cache-Control": "no-store",
            },
        )

    @app.get("/health")
    def health():
        with db.transaction() as conn:
            conn.execute("SELECT 1")
        return {"status": "ok", "component_id": 81, "version": "0.4.0"}

    @app.get("/v1/models")
    def list_models(request: Request):
        require(request, "read")
        return engine.list_models()

    @app.get("/v1/experiments")
    def list_experiments(request: Request, limit: int = Query(default=50, ge=1, le=200)):
        require(request, "read")
        if hasattr(engine, "list_experiments"):
            res = engine.list_experiments(limit=limit)
            return res if isinstance(res, dict) else {"experiments": res}
        with db.transaction() as conn:
            rows = conn.execute(
                "SELECT experiment_id, dataset_sha256, holdout_sha256, selected_model, "
                "selected_version, promoted, summary_json, created_at "
                "FROM experiments ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return {
            "experiments": [
                {
                    "experiment_id": r["experiment_id"],
                    "dataset_sha256": r["dataset_sha256"],
                    "holdout_sha256": r["holdout_sha256"],
                    "selected_model": r["selected_model"],
                    "selected_version": r["selected_version"],
                    "promoted": bool(r["promoted"]),
                    "summary": json.loads(r["summary_json"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]
        }

    @app.get("/v1/experiments/{experiment_id}")
    def get_experiment(experiment_id: str, request: Request):
        require(request, "read")
        clean_id = sanitize_identifier(experiment_id, field="experiment_id")
        return engine.get_experiment(clean_id)

    @app.get("/v1/hypotheses")
    def list_hypotheses(request: Request, experiment_id: str | None = None):
        require(request, "read")
        clean_exp_id = (
            sanitize_identifier(experiment_id, field="experiment_id")
            if experiment_id is not None and experiment_id != ""
            else None
        )
        if hasattr(engine, "get_hypotheses"):
            res = engine.get_hypotheses(experiment_id=clean_exp_id)
            return res if isinstance(res, dict) else {"hypotheses": res}
        with db.transaction() as conn:
            if clean_exp_id is not None:
                rows = conn.execute(
                    "SELECT * FROM hypotheses WHERE experiment_id=? ORDER BY round_num ASC, created_at ASC",
                    (clean_exp_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM hypotheses ORDER BY created_at DESC, round_num ASC LIMIT 200"
                ).fetchall()
        return {
            "hypotheses": [
                {
                    "hypothesis_id": r["hypothesis_id"],
                    "experiment_id": r["experiment_id"],
                    "round_num": r["round_num"],
                    "parent_experiment_id": r["parent_experiment_id"],
                    "model_id": r["model_id"],
                    "rationale": r["rationale"],
                    "params": json.loads(r["params_json"]),
                    "outcome": r["outcome"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]
        }

    @app.post("/v1/loop/run")
    async def run_loop(request: Request):
        actor = require(request, "run_loop")
        try:
            body = await request.json()
        except ValueError as exc:
            raise AgentError("Invalid JSON payload") from exc
        if not isinstance(body, dict) or "dataset" not in body or "config" not in body:
            raise AgentError("Request body must include 'dataset' and 'config'")
        if not isinstance(body["config"], dict):
            raise AgentError("Invalid loop config")
        cfg = dict(body["config"])
        if isinstance(cfg.get("experiment_id"), str):
            cfg["experiment_id"] = sanitize_identifier(cfg["experiment_id"], field="experiment_id")
        if isinstance(cfg.get("parent_experiment_id"), str):
            cfg["parent_experiment_id"] = sanitize_identifier(
                cfg["parent_experiment_id"], field="parent_experiment_id"
            )
        if isinstance(cfg.get("idempotency_key"), str):
            cfg["idempotency_key"] = sanitize_identifier(
                cfg["idempotency_key"], field="idempotency_key"
            )
        if isinstance(cfg.get("hypothesis_note"), str):
            cfg["hypothesis_note"] = sanitize_text(cfg["hypothesis_note"], max_len=512)
        cfg["actor"] = actor
        # The server, not request config/actor text, controls activation authority.
        try:
            auth.authenticate(request.headers.get("authorization", ""), "promote")
            allow_promotion = True
        except PermissionError:
            allow_promotion = False
        return engine.run_improvement_loop(body["dataset"], cfg, allow_promotion=allow_promotion)

    @app.post("/v1/promote")
    def promote(body: PromoteRequest, request: Request):
        actor = require(request, "promote")
        model_id = sanitize_identifier(body.model_id, field="model_id")
        reason = sanitize_text(body.reason, max_len=512)
        return engine.promote(model_id, body.version, actor=actor, reason=reason)

    @app.post("/v1/rollback")
    def rollback(body: RollbackRequest, request: Request):
        actor = require(request, "rollback")
        reason = sanitize_text(body.reason, max_len=512)
        return engine.rollback(actor=actor, reason=reason)

    @app.post("/v1/predict")
    def predict(body: PredictRequest, request: Request):
        require(request, "read")
        model_id = sanitize_identifier(body.model_id, field="model_id")
        signals = engine.predict(model_id, body.version, body.rows)
        return {"model_id": model_id, "version": body.version, "signals": signals}

    @app.post("/v1/ledger/reconcile")
    def reconcile_execution_ledger(body: dict, request: Request):
        actor = require(request, "run_loop")
        # Authenticated role selects host-controlled policy, never a policy in the body.
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", actor):
            raise HTTPException(403, "Ledger role not configured")
        policy_root = db.root / "ledger-policies"
        policy_file = policy_root / (actor + ".json")
        if policy_root.is_symlink() or policy_file.is_symlink() or not policy_file.is_file():
            raise HTTPException(503, "Ledger source policy not configured")
        try:
            if policy_file.stat().st_mode & 0o022:
                raise ValueError("Insecure ledger policy")
            result = reconcile_ledger(body, load_ledger_json(policy_file), actor)
        except (ValueError, OSError, ArithmeticError, RecursionError) as exc:
            raise AgentError("Invalid, unauthorized, stale or unreconcilable ledger input") from exc
        with db.transaction() as connection:
            db.append_audit(
                connection,
                actor=actor,
                action="ledger_reconcile",
                detail={
                    key: result[key]
                    for key in [
                        "schema_version",
                        "input_sha256",
                        "policy_sha256",
                        "output_sha256",
                        "as_of",
                    ]
                },
            )
        return result

    @app.post("/v1/paper/sessions")
    def create_paper_session(body: PaperSessionCreateRequest, request: Request):
        actor = require(request, "run_loop")
        mgr = require_paper()
        sid = (
            sanitize_identifier(body.session_id, field="session_id")
            if body.session_id is not None
            else f"paper-{secrets.token_hex(4)}"
        )
        model_id = sanitize_identifier(body.model_id, field="model_id")
        limits = None
        if body.risk_limits is not None:
            try:
                limits = RiskLimits.model_validate(body.risk_limits)
            except ValidationError as exc:
                raise AgentError("Invalid risk limits") from exc
        return mgr.create_session(
            sid,
            model_id,
            body.version,
            risk_limits=limits,
            initial_capital=body.initial_capital,
            actor=actor,
            auto_rollback_drawdown=body.auto_rollback_drawdown,
            max_stale_seconds=body.max_stale_seconds,
        )

    @app.get("/v1/paper/sessions")
    def list_paper_sessions(request: Request):
        require(request, "read")
        mgr = require_paper()
        res = mgr.list_sessions()
        return res if isinstance(res, dict) else {"sessions": res}

    @app.get("/v1/paper/sessions/{session_id}")
    def get_paper_session(session_id: str, request: Request):
        require(request, "read")
        mgr = require_paper()
        clean_sid = sanitize_identifier(session_id, field="session_id")
        session = mgr.get_session(clean_sid)
        orders = mgr.get_orders(clean_sid)
        order_list = orders["orders"] if isinstance(orders, dict) and "orders" in orders else orders
        if isinstance(session, dict) and "orders" not in session:
            return {**session, "orders": order_list}
        return session

    @app.post("/v1/paper/sessions/{session_id}/step")
    def step_paper_session(session_id: str, body: PaperStepRequest, request: Request):
        actor = require(request, "run_loop")
        mgr = require_paper()
        clean_sid = sanitize_identifier(session_id, field="session_id")
        return mgr.step_session(clean_sid, body.bars, actor=actor)

    @app.post("/v1/portfolio/evaluate")
    def evaluate_portfolio_route(body: PortfolioEvaluateRequest, request: Request):
        require(request, "run_loop")
        clean_universe = {
            sanitize_identifier(sym, field="symbol"): bars
            for sym, bars in body.universe_bars.items()
        }
        clean_signals = {
            sanitize_identifier(sym, field="symbol"): sigs
            for sym, sigs in body.signals_by_symbol.items()
        }
        return evaluate_portfolio(
            clean_universe,
            clean_signals,
            lookback=body.lookback,
            max_leverage=body.max_leverage,
            max_asset_weight=body.max_asset_weight,
            max_drawdown=body.max_drawdown,
            cost_bps=body.cost_bps,
            impact_bps=body.impact_bps,
            risk_aversion=body.risk_aversion,
            turnover_penalty=body.turnover_penalty,
            market_neutral=body.market_neutral,
        )

    @app.post("/v1/cv/cpcv")
    def run_cpcv_route(body: CPCVRequest, request: Request):
        require(request, "run_loop")
        limits = None
        if body.risk_limits is not None:
            try:
                limits = RiskLimits.model_validate(body.risk_limits)
            except ValidationError as exc:
                raise AgentError("Invalid risk limits") from exc
        try:
            return run_cpcv_report(
                body.dataset,
                n_splits=body.n_splits,
                n_test_groups=body.n_test_groups,
                purge_bars=body.purge_bars,
                embargo_bars=body.embargo_bars,
                feature_version=body.feature_version,
                model_kind=body.model_kind,
                risk_limits=limits,
            )
        except NotImplementedError as exc:
            raise HTTPException(501, str(exc)) from exc

    @app.post("/v1/cv/walk-forward")
    def run_walk_forward_route(body: WalkForwardRequest, request: Request):
        actor = require(request, "run_loop")
        wf_fn = getattr(engine, "run_walk_forward", None)
        if wf_fn is None:
            raise HTTPException(501, "Walk-forward engine method unavailable")
        cfg = dict(body.config)
        cfg.setdefault("experiment_id", "walk-forward")
        if isinstance(cfg.get("experiment_id"), str):
            cfg["experiment_id"] = sanitize_identifier(cfg["experiment_id"], field="experiment_id")
        if isinstance(cfg.get("parent_experiment_id"), str):
            cfg["parent_experiment_id"] = sanitize_identifier(
                cfg["parent_experiment_id"], field="parent_experiment_id"
            )
        if isinstance(cfg.get("idempotency_key"), str):
            cfg["idempotency_key"] = sanitize_identifier(
                cfg["idempotency_key"], field="idempotency_key"
            )
        if isinstance(cfg.get("hypothesis_note"), str):
            cfg["hypothesis_note"] = sanitize_text(cfg["hypothesis_note"], max_len=512)
        cfg["actor"] = actor
        clean_kind = sanitize_identifier(body.model_kind, field="model_kind")
        return wf_fn(
            body.dataset,
            cfg,
            train_window=body.train_window,
            test_window=body.test_window,
            expanding=body.expanding,
            model_kind=clean_kind,
        )

    @app.post("/v1/adapters/load")
    def load_adapter_route(body: AdapterLoadRequest, request: Request):
        require(request, "read")
        clean_symbol = (
            sanitize_identifier(body.symbol, field="symbol") if body.symbol is not None else None
        )
        clean_table = sanitize_identifier(body.table, field="table")
        resolved_path = safe_resolve_data_path(body.path, data_root)
        try:
            if body.adapter == "csv":
                adapter = CSVBarAdapter(
                    resolved_path,
                    symbol=clean_symbol or "CSV",
                    align_late=body.align_late,
                )
            elif body.adapter == "json":
                adapter = JSONBarAdapter(
                    resolved_path,
                    symbol=clean_symbol,
                    align_late=body.align_late,
                )
            else:
                adapter = SQLiteBarAdapter(
                    resolved_path,
                    table=clean_table,
                    symbol=clean_symbol,
                    align_late=body.align_late,
                )
            bars = adapter.load_bars()
        except FileNotFoundError as exc:
            raise AgentError("Data file not found") from exc
        return {
            "adapter": body.adapter,
            "symbol": clean_symbol or "LOADED",
            "path": resolved_path.name,
            "count": len(bars),
            "bars": bars,
        }

    @app.get("/v1/audit/verify")
    def verify_audit(request: Request):
        require(request, "read")
        return verify_audit_chain(db)

    @app.get("/v1/telemetry")
    def get_telemetry(request: Request):
        require(request, "read")
        summary = db.get_telemetry_summary()
        audit = verify_audit_chain(db)
        return {
            "status": "ok",
            "component_id": 81,
            "version": "0.4.0",
            "schema_version": 2,
            **summary,
            "audit": audit,
        }

    return app
