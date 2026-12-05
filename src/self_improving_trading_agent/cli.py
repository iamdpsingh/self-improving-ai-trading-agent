"""CLI entrypoint for Self-Improving AI Trading Agent."""

import argparse
import json
import os
from pathlib import Path

import uvicorn

from .api import create_app
from .data import generate_regime_bars
from .loop import TradingAgentEngine
from .security import (
    AgentDatabase,
    AgentError,
    AuthStore,
    canonical_json,
    redact_secrets,
    sanitize_identifier,
    sanitize_text,
    verify_audit_chain,
)

try:
    from .paper import PaperTradingManager
except ImportError:  # pragma: no cover - optional before module merge
    PaperTradingManager = None  # type: ignore[assignment,misc]


def main():
    p = argparse.ArgumentParser(description="Project 81: Self-Improving AI Trading Agent")
    p.add_argument(
        "command",
        choices=[
            "init",
            "generate-data",
            "run-loop",
            "models",
            "experiments",
            "promote",
            "rollback",
            "predict",
            "paper-start",
            "paper-step",
            "telemetry",
            "audit",
            "backup",
            "restore",
            "serve",
        ],
    )
    p.add_argument("--root", default=os.environ.get("TRADING_AGENT_ROOT", ".local/trading_agent"))
    p.add_argument("--file")
    p.add_argument("--out")
    p.add_argument("--model-id")
    p.add_argument("--version", type=int)
    p.add_argument("--session-id")
    p.add_argument("--experiment-id")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--capital", type=float, default=100_000.0)
    p.add_argument("--auto-rollback-drawdown", type=float, default=0.15)
    p.add_argument("--reason")
    p.add_argument("--regime", default="predictable_momentum")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--count", type=int, default=240)
    p.add_argument("--port", type=int, default=8081)
    args = p.parse_args()

    try:
        db = AgentDatabase(args.root)
        auth = AuthStore(args.root)
        engine = TradingAgentEngine(db)
        if args.command == "init":
            tokens = auth.initialize()
            result = {"initialized": True, "roles": sorted(tokens)}
        elif args.command == "generate-data":
            data = {
                "symbol": "SYNTH",
                "bars": generate_regime_bars(count=args.count, seed=args.seed, regime=args.regime),
            }
            if args.out:
                Path(args.out).write_text(canonical_json(data), encoding="utf-8")
            result = {"symbol": "SYNTH", "bars": len(data["bars"]), "regime": args.regime}
        elif args.command == "run-loop":
            payload = json.loads(Path(args.file).read_text(encoding="utf-8"))
            result = engine.run_improvement_loop(payload["dataset"], payload["config"])
        elif args.command == "models":
            result = engine.list_models()
        elif args.command == "experiments":
            if args.experiment_id:
                exp_id = sanitize_identifier(args.experiment_id, field="experiment_id")
                result = engine.get_experiment(exp_id)
            elif hasattr(engine, "list_experiments"):
                res = engine.list_experiments(limit=args.limit)
                result = res if isinstance(res, dict) else {"experiments": res}
            else:
                with db.transaction() as conn:
                    rows = conn.execute(
                        "SELECT experiment_id, dataset_sha256, holdout_sha256, selected_model, "
                        "selected_version, promoted, summary_json, created_at "
                        "FROM experiments ORDER BY created_at DESC LIMIT ?",
                        (args.limit,),
                    ).fetchall()
                result = {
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
        elif args.command == "promote":
            model_id = sanitize_identifier(args.model_id, field="model_id")
            if args.reason is not None:
                result = engine.promote(
                    model_id,
                    args.version,
                    reason=sanitize_text(args.reason, max_len=512),
                )
            else:
                result = engine.promote(model_id, args.version)
        elif args.command == "rollback":
            if args.reason is not None:
                result = engine.rollback(reason=sanitize_text(args.reason, max_len=512))
            else:
                result = engine.rollback()
        elif args.command == "predict":
            model_id = sanitize_identifier(args.model_id, field="model_id")
            if args.version is None or not args.file:
                raise AgentError("--model-id, --version, and --file are required for predict")
            payload = json.loads(Path(args.file).read_text(encoding="utf-8"))
            rows = payload["rows"] if isinstance(payload, dict) else payload
            if not isinstance(rows, list):
                raise AgentError("Predict file must contain a rows list or {'rows': [...]}")
            signals = engine.predict(model_id, args.version, rows)
            result = {"model_id": model_id, "version": args.version, "signals": signals}
        elif args.command == "paper-start":
            paper_cls = PaperTradingManager
            if paper_cls is None:
                try:
                    from .paper import PaperTradingManager as _PaperTradingManager

                    paper_cls = _PaperTradingManager
                except ImportError as exc:
                    raise AgentError("PaperTradingManager unavailable") from exc
            sid = sanitize_identifier(args.session_id, field="session_id")
            model_id = sanitize_identifier(args.model_id, field="model_id")
            if args.version is None:
                raise AgentError("--version is required for paper-start")
            result = paper_cls(db, engine).create_session(
                sid,
                model_id,
                args.version,
                initial_capital=args.capital,
                auto_rollback_drawdown=args.auto_rollback_drawdown,
            )
        elif args.command == "paper-step":
            paper_cls = PaperTradingManager
            if paper_cls is None:
                try:
                    from .paper import PaperTradingManager as _PaperTradingManager

                    paper_cls = _PaperTradingManager
                except ImportError as exc:
                    raise AgentError("PaperTradingManager unavailable") from exc
            sid = sanitize_identifier(args.session_id, field="session_id")
            if not args.file:
                raise AgentError("--file is required for paper-step")
            payload = json.loads(Path(args.file).read_text(encoding="utf-8"))
            bars = payload["bars"] if isinstance(payload, dict) else payload
            if not isinstance(bars, list):
                raise AgentError("Paper step file must contain a bars list or {'bars': [...]}")
            result = paper_cls(db, engine).step_session(sid, bars)
        elif args.command == "telemetry":
            result = {
                "status": "ok",
                "component_id": 81,
                "schema_version": 2,
                **db.get_telemetry_summary(),
                "audit": verify_audit_chain(db),
            }
        elif args.command == "audit":
            result = verify_audit_chain(db)
        elif args.command == "backup":
            result = db.backup(args.out)
        elif args.command == "restore":
            result = db.restore(args.file)
        else:
            uvicorn.run(create_app(args.root), host="127.0.0.1", port=args.port, access_log=False)
            return
        print(canonical_json(result))
    except (ValueError, KeyError, OSError, TypeError) as exc:
        p.exit(2, canonical_json({"error": redact_secrets(str(exc))}) + "\n")


if __name__ == "__main__":
    main()
