"""CLI entrypoint for Self-Improving AI Trading Agent."""

import argparse
import json
import os
from pathlib import Path

import uvicorn

from .api import create_app
from .data import generate_regime_bars
from .loop import TradingAgentEngine
from .security import AgentDatabase, AuthStore, canonical_json, verify_audit_chain


def main():
    p = argparse.ArgumentParser(description="Project 81: Self-Improving AI Trading Agent")
    p.add_argument(
        "command",
        choices=[
            "init",
            "generate-data",
            "run-loop",
            "models",
            "promote",
            "rollback",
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
        elif args.command == "promote":
            result = engine.promote(args.model_id, args.version)
        elif args.command == "rollback":
            result = engine.rollback()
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
    except (ValueError, KeyError, OSError) as exc:
        p.exit(2, canonical_json({"error": str(exc)}) + "\n")


if __name__ == "__main__":
    main()
