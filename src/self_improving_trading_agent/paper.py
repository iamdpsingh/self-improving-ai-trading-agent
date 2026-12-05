"""Stateful, idempotent paper-trading session engine with RiskGuard and auto-rollback."""

import json
import math
from datetime import datetime

import numpy as np
from pydantic import ValidationError

from . import data as _data_mod
from .artifacts import predict_artifact
from .data import MarketBar
from .loop import TradingAgentEngine, compute_causal_feature_row, sanitize_identifier
from .security import AgentDatabase, AgentError, canonical_json, now_utc
from .simulator import RiskLimits

_PAPER_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS paper_sessions(
    session_id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    status TEXT NOT NULL,
    state_json TEXT NOT NULL,
    last_bar_ts TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_orders(
    order_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    bar_ts TEXT NOT NULL,
    signal REAL NOT NULL,
    target_pos REAL NOT NULL,
    filled_pos REAL NOT NULL,
    fill_cost REAL NOT NULL,
    step_pnl REAL NOT NULL,
    equity REAL NOT NULL,
    drawdown REAL NOT NULL,
    risk_event TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(session_id, bar_ts)
);
"""


def _extract_feature_row(bars: list[dict], feature_version: str) -> list[float]:
    """Extract the latest causal feature row using data.py's feature builder when available."""
    if hasattr(_data_mod, "compute_causal_features"):
        feats = _data_mod.compute_causal_features(bars, feature_version=feature_version)
        return [float(x) for x in feats[-1]]
    return compute_causal_feature_row(bars, feature_version=feature_version)


class PaperTradingManager:
    """Manages persistent paper-trading sessions with causal bar validation, RiskLimits, and auto-rollback."""

    def __init__(self, db: AgentDatabase, engine: TradingAgentEngine):
        self.db = db
        self.engine = engine

    @staticmethod
    def _ensure_tables(db) -> None:
        existing = {
            r[0]
            for r in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('paper_sessions', 'paper_orders')"
            ).fetchall()
        }
        if len(existing) < 2:
            db.executescript(_PAPER_SCHEMA_SQL)

    def create_session(
        self,
        session_id: str,
        model_id: str,
        version: int,
        *,
        risk_limits: RiskLimits | dict | None = None,
        initial_capital: float = 100_000.0,
        actor: str = "operator",
        auto_rollback_drawdown: float = 0.15,
        max_stale_seconds: float = 86400 * 7,
    ) -> dict:
        """Create and persist a new paper-trading session pinned to a checksum-verified model."""
        sanitize_identifier(session_id, field="session_id")
        sanitize_identifier(model_id, field="model_id")
        sanitize_identifier(actor, field="actor")
        if not isinstance(version, int) or version < 1:
            raise AgentError("Invalid model version")
        if not math.isfinite(initial_capital) or initial_capital <= 0.0:
            raise AgentError("initial_capital must be positive")
        if not math.isfinite(auto_rollback_drawdown) or not (0.0 < auto_rollback_drawdown <= 0.95):
            raise AgentError("auto_rollback_drawdown must be in (0, 0.95]")
        if not math.isfinite(max_stale_seconds) or max_stale_seconds <= 0.0:
            raise AgentError("max_stale_seconds must be positive")
        try:
            limits = (
                RiskLimits.model_validate(risk_limits)
                if isinstance(risk_limits, dict)
                else (risk_limits or RiskLimits())
            )
        except ValidationError as exc:
            raise AgentError("Invalid risk_limits configuration") from exc

        created = now_utc()
        with self.db.transaction() as db:
            self._ensure_tables(db)
            if db.execute(
                "SELECT 1 FROM paper_sessions WHERE session_id=?", (session_id,)
            ).fetchone():
                raise AgentError("Duplicate paper session_id")
            model_row = db.execute(
                "SELECT * FROM models WHERE model_id=? AND version=?", (model_id, version)
            ).fetchone()
            artifact = self.engine._checked_artifact(model_row)
            if model_row["status"] == "rejected":
                raise AgentError("Cannot create paper session for rejected model")
            feature_version = artifact.get("feature_version") or (
                "v2" if len(artifact["mean"]) == 14 else "v1"
            )
            state = {
                "initial_capital": float(initial_capital),
                "equity": float(initial_capital),
                "peak_equity": float(initial_capital),
                "drawdown": 0.0,
                "position": 0.0,
                "last_close": None,
                "total_cost_drag": 0.0,
                "processed_bars": 0,
                "skipped_replays": 0,
                "risk_violations": 0,
                "auto_rollback_drawdown": float(auto_rollback_drawdown),
                "max_stale_seconds": float(max_stale_seconds),
                "feature_version": feature_version,
                "risk_limits": limits.model_dump(),
                "history_bars": [],
                "halt_reason": None,
                "rollback_result": None,
            }
            db.execute(
                "INSERT INTO paper_sessions(session_id, model_id, version, status, state_json, last_bar_ts, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?)",
                (
                    session_id,
                    model_id,
                    version,
                    "active",
                    canonical_json(state),
                    None,
                    created,
                    created,
                ),
            )
            self.db.append_audit(
                db,
                actor=actor,
                action="paper_create_session",
                detail={
                    "session_id": session_id,
                    "model_id": model_id,
                    "version": version,
                    "initial_capital": float(initial_capital),
                    "feature_version": feature_version,
                },
            )
        return self.get_session(session_id)

    def step_session(self, session_id: str, bars: list[dict], *, actor: str = "operator") -> dict:
        """Idempotently process new market bars, enforce RiskLimits, and trigger auto-rollback if breached."""
        sanitize_identifier(session_id, field="session_id")
        sanitize_identifier(actor, field="actor")
        if not isinstance(bars, list) or not bars:
            raise AgentError("Non-empty bar list required")

        validated_bars: list[MarketBar] = []
        for raw_bar in bars:
            try:
                bar = MarketBar.model_validate(raw_bar)
            except ValidationError as exc:
                raise AgentError("Invalid market bar payload") from exc
            if bar.available_at > bar.timestamp:
                raise AgentError("Causal violation: bar available_at exceeds decision timestamp")
            validated_bars.append(bar)

        rollback_triggered = False
        rollback_reason: str | None = None
        with self.db.transaction() as db:
            self._ensure_tables(db)
            sess_row = db.execute(
                "SELECT * FROM paper_sessions WHERE session_id=?", (session_id,)
            ).fetchone()
            if not sess_row:
                raise AgentError("Paper session not found")

            model_id = sess_row["model_id"]
            version = int(sess_row["version"])
            model_row = db.execute(
                "SELECT * FROM models WHERE model_id=? AND version=?", (model_id, version)
            ).fetchone()
            self.engine._checked_artifact(model_row)

            state = json.loads(sess_row["state_json"])
            status = sess_row["status"]
            last_bar_ts = sess_row["last_bar_ts"]
            limits = RiskLimits.model_validate(state["risk_limits"])
            existing_ts = {
                r[0]
                for r in db.execute(
                    "SELECT bar_ts FROM paper_orders WHERE session_id=?", (session_id,)
                ).fetchall()
            }

            processed_now = 0
            skipped_now = 0
            new_orders: list[dict] = []
            risk_events: list[str] = []

            if status != "active":
                for bar in validated_bars:
                    if bar.timestamp in existing_ts:
                        skipped_now += 1
                        state["skipped_replays"] += 1
                if skipped_now:
                    db.execute(
                        "UPDATE paper_sessions SET state_json=?, updated_at=? WHERE session_id=?",
                        (canonical_json(state), now_utc(), session_id),
                    )
                return {
                    "session_id": session_id,
                    "status": status,
                    "processed_count": 0,
                    "skipped_count": skipped_now,
                    "equity": state["equity"],
                    "drawdown": state["drawdown"],
                    "position": state["position"],
                    "last_bar_ts": last_bar_ts,
                    "risk_events": [state["halt_reason"]] if state.get("halt_reason") else [],
                    "halted": True,
                    "halt_reason": state.get("halt_reason"),
                    "rollback_triggered": False,
                    "rollback_result": state.get("rollback_result"),
                    "orders": [],
                }

            history_bars: list[dict] = state["history_bars"]
            for bar in validated_bars:
                if bar.timestamp in existing_ts:
                    skipped_now += 1
                    state["skipped_replays"] += 1
                    continue
                if last_bar_ts is not None and bar.timestamp <= last_bar_ts:
                    raise AgentError("Out-of-order bar timestamp")

                if last_bar_ts is not None:
                    prev_dt = datetime.fromisoformat(last_bar_ts.replace("Z", "+00:00"))
                    cur_dt = datetime.fromisoformat(bar.timestamp.replace("Z", "+00:00"))
                    gap_sec = (cur_dt - prev_dt).total_seconds()
                    if gap_sec > state["max_stale_seconds"]:
                        status = "halted"
                        state["halt_reason"] = "stale_market_data_outage"
                        state["position"] = 0.0
                        state["risk_violations"] += 1
                        risk_events.append("stale_market_data_outage")
                        self.db.append_audit(
                            db,
                            actor=actor,
                            action="paper_halt",
                            detail={
                                "session_id": session_id,
                                "reason": "stale_market_data_outage",
                                "gap_seconds": gap_sec,
                            },
                        )
                        break

                history_bars.append(bar.model_dump())
                if len(history_bars) > 64:
                    del history_bars[:-64]

                prev_pos = float(state["position"])
                prev_close = state.get("last_close")
                step_ret_asset = (
                    (bar.close - float(prev_close)) / float(prev_close)
                    if prev_close is not None and float(prev_close) > 0.0
                    else 0.0
                )

                if len(history_bars) < 2:
                    raw_signal = 0.0
                else:
                    feat_row = _extract_feature_row(history_bars, state["feature_version"])
                    # Load artifact directly inside current transaction to avoid nested SQLite lock
                    artifact = self.engine._checked_artifact(model_row)
                    raw_signal = float(predict_artifact(artifact, [feat_row])[0])

                # Enforce RiskLimits on target and filled position
                if not math.isfinite(raw_signal):
                    state["risk_violations"] += 1
                    desired_pos = 0.0
                else:
                    desired_pos = float(
                        np.clip(raw_signal, -limits.max_leverage, limits.max_leverage)
                    )
                    if abs(desired_pos - raw_signal) > 1e-9:
                        state["risk_violations"] += 1
                    delta = desired_pos - prev_pos
                    if abs(delta) > limits.max_daily_turnover:
                        desired_pos = prev_pos + math.copysign(limits.max_daily_turnover, delta)
                        state["risk_violations"] += 1

                desired_delta = desired_pos - prev_pos
                if limits.max_volume_participation < 1.0 or bar.volume <= 0.0:
                    pos_vols = [b["volume"] for b in history_bars if b["volume"] > 0.0]
                    med_vol = float(np.median(pos_vols)) if pos_vols else 1.0
                    rel_liq = max(0.0, bar.volume / max(med_vol, 1e-9))
                    max_part = limits.max_daily_turnover * limits.max_volume_participation * rel_liq
                    if abs(desired_delta) > max_part:
                        filled_pos = prev_pos + math.copysign(max_part, desired_delta)
                    else:
                        filled_pos = desired_pos
                else:
                    filled_pos = desired_pos

                turnover = abs(filled_pos - prev_pos)
                tx_cost = turnover * (limits.cost_bps * 1e-4)
                impact_cost = (turnover**1.5) * (limits.impact_bps * 1e-4)
                spread_cost = turnover * (0.5 * limits.spread_bps * 1e-4)
                borrow_cost = abs(min(0.0, prev_pos)) * ((limits.borrow_bps_annual / 252.0) * 1e-4)
                fill_cost_frac = tx_cost + impact_cost + spread_cost + borrow_cost

                step_net_ret = prev_pos * step_ret_asset - fill_cost_frac
                step_pnl = float(state["equity"]) * step_net_ret
                new_equity = max(1e-6, float(state["equity"]) + step_pnl)
                peak_equity = max(float(state["peak_equity"]), new_equity)
                drawdown = (peak_equity - new_equity) / peak_equity

                risk_event: str | None = None
                if drawdown > state["auto_rollback_drawdown"]:
                    risk_event = "auto_rollback_drawdown_breached"
                    risk_events.append(risk_event)
                    state["risk_violations"] += 1
                    filled_pos = 0.0
                    status = "rolled_back"
                    state["halt_reason"] = risk_event
                    rollback_triggered = True
                    rollback_reason = f"paper_auto_rollback:{session_id}"
                elif drawdown > limits.max_drawdown:
                    risk_event = "max_drawdown_breached"
                    risk_events.append(risk_event)
                    state["risk_violations"] += 1
                    filled_pos = 0.0
                    status = "halted"
                    state["halt_reason"] = risk_event

                state["equity"] = new_equity
                state["peak_equity"] = peak_equity
                state["drawdown"] = drawdown
                state["position"] = filled_pos
                state["last_close"] = bar.close
                state["total_cost_drag"] += fill_cost_frac
                state["processed_bars"] += 1
                last_bar_ts = bar.timestamp

                order_ts = now_utc()
                db.execute(
                    "INSERT INTO paper_orders(session_id, bar_ts, signal, target_pos, filled_pos, fill_cost, step_pnl, equity, drawdown, risk_event, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        session_id,
                        bar.timestamp,
                        raw_signal,
                        desired_pos,
                        filled_pos,
                        fill_cost_frac,
                        step_pnl,
                        new_equity,
                        drawdown,
                        risk_event,
                        order_ts,
                    ),
                )
                existing_ts.add(bar.timestamp)
                new_orders.append(
                    {
                        "session_id": session_id,
                        "bar_ts": bar.timestamp,
                        "signal": raw_signal,
                        "target_pos": desired_pos,
                        "filled_pos": filled_pos,
                        "fill_cost": fill_cost_frac,
                        "step_pnl": step_pnl,
                        "equity": new_equity,
                        "drawdown": drawdown,
                        "risk_event": risk_event,
                        "created_at": order_ts,
                    }
                )
                processed_now += 1
                if status != "active":
                    break

            state["history_bars"] = history_bars
            db.execute(
                "UPDATE paper_sessions SET status=?, state_json=?, last_bar_ts=?, updated_at=? WHERE session_id=?",
                (status, canonical_json(state), last_bar_ts, now_utc(), session_id),
            )
            if processed_now > 0 or risk_events:
                self.db.append_audit(
                    db,
                    actor=actor,
                    action="paper_step_session",
                    detail={
                        "session_id": session_id,
                        "processed_count": processed_now,
                        "skipped_count": skipped_now,
                        "status": status,
                        "equity": state["equity"],
                        "drawdown": state["drawdown"],
                        "risk_events": risk_events,
                    },
                )

        # Execute deployment rollback outside the open SQLite transaction to avoid lock contention
        rollback_result = None
        if rollback_triggered and rollback_reason:
            try:
                rollback_result = self.engine.rollback(actor=actor, reason=rollback_reason)
            except AgentError as exc:
                rollback_result = {"rolled_back": False, "detail": str(exc)}
            with self.db.transaction() as db:
                row = db.execute(
                    "SELECT state_json FROM paper_sessions WHERE session_id=?", (session_id,)
                ).fetchone()
                if row:
                    cur_state = json.loads(row["state_json"])
                    cur_state["rollback_result"] = rollback_result
                    db.execute(
                        "UPDATE paper_sessions SET state_json=?, updated_at=? WHERE session_id=?",
                        (canonical_json(cur_state), now_utc(), session_id),
                    )

        return {
            "session_id": session_id,
            "status": status,
            "processed_count": processed_now,
            "skipped_count": skipped_now,
            "equity": state["equity"],
            "drawdown": state["drawdown"],
            "position": state["position"],
            "last_bar_ts": last_bar_ts,
            "risk_events": risk_events,
            "halted": status != "active",
            "halt_reason": state.get("halt_reason"),
            "rollback_triggered": rollback_triggered,
            "rollback_result": rollback_result,
            "orders": new_orders,
        }

    def get_session(self, session_id: str) -> dict:
        """Return persistent state and summary for a paper-trading session."""
        sanitize_identifier(session_id, field="session_id")
        with self.db.transaction() as db:
            self._ensure_tables(db)
            row = db.execute(
                "SELECT * FROM paper_sessions WHERE session_id=?", (session_id,)
            ).fetchone()
            if not row:
                raise AgentError("Paper session not found")
            order_count = int(
                db.execute(
                    "SELECT COUNT(*) FROM paper_orders WHERE session_id=?", (session_id,)
                ).fetchone()[0]
            )
        state = json.loads(row["state_json"])
        return {
            "session_id": row["session_id"],
            "model_id": row["model_id"],
            "version": row["version"],
            "status": row["status"],
            "last_bar_ts": row["last_bar_ts"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "order_count": order_count,
            "state": {k: v for k, v in state.items() if k != "history_bars"},
        }

    def list_sessions(self) -> dict:
        """List all paper-trading sessions ordered by most recently updated."""
        with self.db.transaction() as db:
            self._ensure_tables(db)
            rows = db.execute("SELECT * FROM paper_sessions ORDER BY updated_at DESC").fetchall()
        sessions = []
        for r in rows:
            st = json.loads(r["state_json"])
            sessions.append(
                {
                    "session_id": r["session_id"],
                    "model_id": r["model_id"],
                    "version": r["version"],
                    "status": r["status"],
                    "equity": st["equity"],
                    "drawdown": st["drawdown"],
                    "position": st["position"],
                    "processed_bars": st["processed_bars"],
                    "last_bar_ts": r["last_bar_ts"],
                    "updated_at": r["updated_at"],
                }
            )
        return {"sessions": sessions}

    def get_orders(self, session_id: str) -> dict:
        """Return chronological fill/order ledger for a paper-trading session."""
        sanitize_identifier(session_id, field="session_id")
        with self.db.transaction() as db:
            self._ensure_tables(db)
            if not db.execute(
                "SELECT 1 FROM paper_sessions WHERE session_id=?", (session_id,)
            ).fetchone():
                raise AgentError("Paper session not found")
            rows = db.execute(
                "SELECT * FROM paper_orders WHERE session_id=? ORDER BY order_id ASC",
                (session_id,),
            ).fetchall()
        return {"orders": [dict(r) for r in rows]}
