"""CLI entrypoint for Self-Improving AI Trading Agent."""

import argparse
import json
import os
from pathlib import Path

import uvicorn

from .adapters import CSVBarAdapter, JSONBarAdapter, SQLiteBarAdapter
from .api import create_app, run_cpcv_report
from .data import generate_regime_bars
from .ledger import load_ledger_json, reconcile_ledger
from .loop import TradingAgentEngine
from .paper import PaperTradingManager
from .portfolio import evaluate_portfolio
from .security import (
    AgentDatabase,
    AgentError,
    AuthStore,
    canonical_json,
    redact_secrets,
    safe_resolve_data_path,
    sanitize_identifier,
    sanitize_text,
    verify_audit_chain,
)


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
            "ledger-reconcile",
            "paper-start",
            "paper-step",
            "portfolio-eval",
            "walk-forward",
            "cpcv",
            "ingest",
            "telemetry",
            "audit",
            "backup",
            "restore",
            "serve",
        ],
    )
    p.add_argument("--root", default=os.environ.get("TRADING_AGENT_ROOT", ".local/trading_agent"))
    p.add_argument("--ledger-policy")
    p.add_argument("--principal", default="operator")
    p.add_argument("--data-dir")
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
    p.add_argument("--adapter", choices=["csv", "json", "sqlite"], default="csv")
    p.add_argument("--symbol")
    p.add_argument("--table", default="market_bars")
    p.add_argument("--align-late", action="store_true")
    p.add_argument("--train-window", type=int, default=80)
    p.add_argument("--test-window", type=int, default=20)
    p.add_argument("--no-expanding", action="store_true")
    p.add_argument("--model-kind", default="ridge_alpha")
    p.add_argument("--n-splits", type=int, default=6)
    p.add_argument("--n-test-groups", type=int, default=2)
    p.add_argument("--feature-version", choices=["v1", "v2"], default=None)
    p.add_argument("--cpcv-model-kind", choices=["ridge", "elastic_net", "both"], default="both")
    p.add_argument("--write-tokens")
    args = p.parse_args()

    try:
        db = AgentDatabase(args.root)
        auth = AuthStore(args.root)
        engine = TradingAgentEngine(db)
        if args.command == "init":
            tokens = auth.initialize()
            result: dict = {"initialized": True, "roles": sorted(tokens)}
            if args.write_tokens:
                tok_path = Path(args.write_tokens)
                if tok_path.is_symlink():
                    raise AgentError("Symlink token output path rejected")
                tok_path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
                fd = os.open(
                    tok_path,
                    os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                )
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(canonical_json(tokens))
                result["tokens_file"] = str(tok_path)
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
        elif args.command == "ledger-reconcile":
            if not args.file or not args.ledger_policy:
                raise AgentError("--file and --ledger-policy are required")
            try:
                result = reconcile_ledger(
                    load_ledger_json(args.file),
                    load_ledger_json(args.ledger_policy),
                    args.principal,
                )
            except (ValueError, OSError, ArithmeticError, RecursionError) as exc:
                raise AgentError(
                    "Invalid, unauthorized, stale or unreconcilable ledger input"
                ) from exc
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
        elif args.command == "portfolio-eval":
            if not args.file:
                raise AgentError("--file is required for portfolio-eval")
            payload = json.loads(Path(args.file).read_text(encoding="utf-8"))
            if (
                not isinstance(payload, dict)
                or "universe_bars" not in payload
                or "signals_by_symbol" not in payload
            ):
                raise AgentError(
                    "Portfolio file must contain 'universe_bars' and 'signals_by_symbol'"
                )
            kwargs = {
                k: payload[k]
                for k in (
                    "lookback",
                    "max_leverage",
                    "max_asset_weight",
                    "max_drawdown",
                    "cost_bps",
                    "impact_bps",
                    "risk_aversion",
                    "turnover_penalty",
                    "market_neutral",
                )
                if k in payload
            }
            result = evaluate_portfolio(
                payload["universe_bars"], payload["signals_by_symbol"], **kwargs
            )
            if args.out:
                Path(args.out).write_text(canonical_json(result), encoding="utf-8")
        elif args.command == "walk-forward":
            wf_fn = getattr(engine, "run_walk_forward", None)
            if wf_fn is None:
                raise AgentError("Walk-forward engine method unavailable")
            if not args.file:
                raise AgentError("--file is required for walk-forward")
            payload = json.loads(Path(args.file).read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise AgentError("Walk-forward file must be a JSON object")
            dataset = payload["dataset"] if "dataset" in payload else payload
            config = payload.get("config") or {"experiment_id": "cli-walk-forward"}
            result = wf_fn(
                dataset,
                config,
                train_window=args.train_window,
                test_window=args.test_window,
                expanding=not args.no_expanding,
                model_kind=sanitize_identifier(args.model_kind, field="model_kind"),
            )
            if args.out:
                Path(args.out).write_text(canonical_json(result), encoding="utf-8")
        elif args.command == "cpcv":
            if not args.file:
                raise AgentError("--file is required for cpcv")
            payload = json.loads(Path(args.file).read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise AgentError("CPCV file must be a JSON object")
            dataset = payload["dataset"] if "dataset" in payload else payload
            try:
                result = run_cpcv_report(
                    dataset,
                    n_splits=args.n_splits,
                    n_test_groups=args.n_test_groups,
                    feature_version=args.feature_version,
                    model_kind=args.cpcv_model_kind,
                )
            except NotImplementedError as exc:
                raise AgentError(str(exc)) from exc
            if args.out:
                Path(args.out).write_text(canonical_json(result), encoding="utf-8")
        elif args.command == "ingest":
            if not args.file:
                raise AgentError("--file is required for ingest")
            data_dir = Path(args.data_dir) if args.data_dir else (Path(args.root) / "datasets")
            if not data_dir.is_symlink():
                data_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
            resolved = safe_resolve_data_path(args.file, data_dir)
            clean_sym = (
                sanitize_identifier(args.symbol, field="symbol")
                if args.symbol is not None
                else None
            )
            clean_tbl = sanitize_identifier(args.table, field="table")
            if args.adapter == "csv":
                adapter = CSVBarAdapter(
                    resolved, symbol=clean_sym or "CSV", align_late=args.align_late
                )
            elif args.adapter == "json":
                adapter = JSONBarAdapter(resolved, symbol=clean_sym, align_late=args.align_late)
            else:
                adapter = SQLiteBarAdapter(
                    resolved, table=clean_tbl, symbol=clean_sym, align_late=args.align_late
                )
            try:
                bars = adapter.load_bars()
            except FileNotFoundError as exc:
                raise AgentError("Data file not found") from exc
            sym_out = clean_sym or "LOADED"
            if args.out:
                Path(args.out).write_text(
                    canonical_json({"symbol": sym_out, "bars": bars}), encoding="utf-8"
                )
            result = {
                "adapter": args.adapter,
                "symbol": sym_out,
                "count": len(bars),
                "bars": bars,
            }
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
            uvicorn.run(
                create_app(args.root, allowed_data_dir=args.data_dir),
                host="127.0.0.1",
                port=args.port,
                access_log=False,
            )
            return
        print(canonical_json(result))
    except (ValueError, KeyError, OSError, TypeError) as exc:
        p.exit(2, canonical_json({"error": redact_secrets(str(exc))}) + "\n")


if __name__ == "__main__":
    main()
