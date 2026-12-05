"""Authenticated FastAPI service for Self-Improving AI Trading Agent."""

import json
import logging
import secrets
import sqlite3
import time

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .loop import TradingAgentEngine
from .security import (
    AgentDatabase,
    AgentError,
    AuthStore,
    redact_secrets,
    sanitize_identifier,
    sanitize_text,
    verify_audit_chain,
)
from .simulator import RiskLimits

logger = logging.getLogger(__name__)

try:
    from .paper import PaperTradingManager
except ImportError:  # pragma: no cover - optional before module merge
    PaperTradingManager = None  # type: ignore[assignment,misc]


class PromoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str
    version: int = Field(ge=1)
    reason: str = "manual_promotion"


class RollbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str = "operator_rollback"


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str
    version: int = Field(ge=1)
    rows: list[list[float]] = Field(min_length=1, max_length=20_000)


class PaperSessionCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str | None = None
    model_id: str
    version: int = Field(ge=1)
    initial_capital: float = Field(default=100_000.0, gt=0.0)
    auto_rollback_drawdown: float = Field(default=0.15, gt=0.01, le=0.95)
    max_stale_seconds: int = Field(default=86400 * 7, ge=60)
    risk_limits: dict | None = None


class PaperStepRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bars: list[dict] = Field(min_length=1, max_length=20_000)


def create_app(root: str = ".local/trading_agent") -> FastAPI:
    db = AgentDatabase(root)
    auth = AuthStore(root)
    engine = TradingAgentEngine(db)
    paper_cls = PaperTradingManager
    if paper_cls is None:
        try:
            from .paper import PaperTradingManager as _PaperTradingManager

            paper_cls = _PaperTradingManager
        except ImportError:  # pragma: no cover - optional before module merge
            paper_cls = None
    paper = paper_cls(db, engine) if paper_cls is not None else None
    app = FastAPI(title="Self-Improving AI Trading Agent", version="0.3.0")

    def require(request: Request, perm: str) -> str:
        header = request.headers.get("authorization", "")
        try:
            return auth.authenticate(header, perm)
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except AgentError as exc:
            raise HTTPException(401, str(exc), headers={"WWW-Authenticate": "Bearer"}) from exc

    def require_paper():
        if paper is None:
            raise HTTPException(503, "Paper trading manager unavailable")
        return paper

    @app.middleware("http")
    async def telemetry_middleware(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        if request.url.path.startswith("/v1/"):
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
        return {"status": "ok", "component_id": 81, "version": "0.3.0"}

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
            "version": "0.3.0",
            "schema_version": 2,
            **summary,
            "audit": audit,
        }

    return app
