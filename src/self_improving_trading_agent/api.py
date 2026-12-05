"""Authenticated FastAPI service for Self-Improving AI Trading Agent."""

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from .loop import TradingAgentEngine
from .security import AgentDatabase, AgentError, AuthStore, redact_secrets, verify_audit_chain


class PromoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str
    version: int
    reason: str = "manual_promotion"


class RollbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str = "operator_rollback"


def create_app(root: str = ".local/trading_agent") -> FastAPI:
    db = AgentDatabase(root)
    auth = AuthStore(root)
    engine = TradingAgentEngine(db)
    app = FastAPI(title="Self-Improving AI Trading Agent", version="0.2.0")

    def require(request: Request, perm: str) -> str:
        header = request.headers.get("authorization", "")
        try:
            return auth.authenticate(header, perm)
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except AgentError as exc:
            raise HTTPException(401, str(exc), headers={"WWW-Authenticate": "Bearer"}) from exc

    @app.exception_handler(AgentError)
    async def handle_agent_error(request: Request, exc: AgentError):
        return JSONResponse({"detail": redact_secrets(str(exc))}, status_code=400)

    @app.get("/health")
    def health():
        with db.transaction() as conn:
            conn.execute("SELECT 1")
        return {"status": "ok", "component_id": 81, "version": "0.2.0"}

    @app.get("/v1/models")
    def list_models(request: Request):
        require(request, "read")
        return engine.list_models()

    @app.get("/v1/experiments/{experiment_id}")
    def get_experiment(experiment_id: str, request: Request):
        require(request, "read")
        return engine.get_experiment(experiment_id)

    @app.post("/v1/loop/run")
    async def run_loop(request: Request):
        actor = require(request, "run_loop")
        body = await request.json()
        cfg = dict(body.get("config", {}))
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
        return engine.promote(body.model_id, body.version, actor=actor, reason=body.reason)

    @app.post("/v1/rollback")
    def rollback(body: RollbackRequest, request: Request):
        actor = require(request, "rollback")
        return engine.rollback(actor=actor, reason=body.reason)

    @app.get("/v1/audit/verify")
    def verify_audit(request: Request):
        require(request, "read")
        return verify_audit_chain(db)

    return app
