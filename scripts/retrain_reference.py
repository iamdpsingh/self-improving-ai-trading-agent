"""Train complete synthetic reference predictors; never replace or activate user models."""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

from self_improving_trading_agent.artifacts import SCHEMA, predict_artifact
from self_improving_trading_agent.data import CausalMarketDataset, generate_regime_bars
from self_improving_trading_agent.loop import LoopConfig, TradingAgentEngine, _train_and_predict
from self_improving_trading_agent.security import AgentDatabase, canonical_json, sha256_hex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--experiment-id", default="reference-retrain-2026-12-05")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists; retain prior evidence and choose a new directory")
    if args.root.exists() or args.root.is_symlink():
        parser.error(
            "Choose a fresh dedicated reference workspace; existing user state is preserved"
        )
    args.out.mkdir(parents=True, mode=0o700)

    dataset = {
        "symbol": "ORIGINAL-SYNTHETIC-REFERENCE",
        "bars": generate_regime_bars(count=400, seed=args.seed, regime="predictable_momentum"),
    }
    config = LoopConfig(experiment_id=args.experiment_id, seed=args.seed, actor="reference-retrain")
    splits = CausalMarketDataset.model_validate(dataset).build_features_and_splits()
    kinds = ("ridge_alpha", "hist_gbm", "pytorch_mlp")
    checks = []

    def write(name, value):
        path = args.out / name
        path.write_text(canonical_json(value) + "\n", encoding="utf-8")
        return path

    write("synthetic-dataset.json", dataset)
    write("config.json", config.model_dump())
    for kind in kinds:
        candidate = _train_and_predict(
            kind,
            splits["x_train"],
            splits["y_train"],
            splits["x_val"],
            splits["x_holdout"],
            args.seed,
        )
        artifact = {
            "schema": SCHEMA,
            "model_id": kind,
            "version": 1,
            **{k: candidate[k] for k in ("framework", "weights", "mean", "scale", "gain")},
        }
        path = write(kind + ".json", artifact)
        probe = write(
            kind + "-reload-check.json",
            {
                "artifact": artifact,
                "rows": splits["x_val"].tolist(),
                "expected": candidate["val_signals"].tolist(),
            },
        )
        # Compare to fitted sklearn/PyTorch predictions in a fresh interpreter.
        code = (
            "import json,sys,numpy as np; "
            "from self_improving_trading_agent.artifacts import predict_artifact; "
            "d=json.load(open(sys.argv[1])); "
            "np.testing.assert_allclose(predict_artifact(d['artifact'],d['rows']), "
            "d['expected'],atol=1e-5,rtol=1e-5); print('PASS')"
        )
        subprocess.run(  # noqa: S603 — fixed local inference code, no shell/user code
            [sys.executable, "-c", code, str(probe)],
            check=True,
            timeout=30,
            capture_output=True,
            text=True,
        )
        np.testing.assert_allclose(
            predict_artifact(artifact, splits["x_val"]),
            candidate["val_signals"],
            atol=1e-5,
            rtol=1e-5,
        )
        checks.append(
            {
                "model_id": kind,
                "artifact": path.name,
                "sha256": sha256_hex(path.read_bytes()),
                "fresh_process_reload": "passed",
            }
        )

    # Use the existing acceptance policy unchanged. Only its validation-selected
    # candidate may be scored on holdout. Local reference runs cannot activate it.
    db = AgentDatabase(args.root)
    engine = TradingAgentEngine(db)
    outcome = engine.run_improvement_loop(dataset, config.model_dump(), allow_promotion=False)
    write("acceptance.json", outcome)
    for item in checks:
        item["acceptance_qualified"] = bool(
            outcome["acceptance_passed"] and item["model_id"] == outcome["selected_model"]
        )
    if engine.list_models()["active_deployment"] is not None:
        raise RuntimeError("Reference run must use its own non-deployed workspace")
    manifest = {
        "schema": "reference-retraining-v1",
        "source": "original_synthetic_only",
        "dataset_sha256": splits["dataset_sha256"],
        "holdout_sha256": splits["holdout_sha256"],
        "seed": args.seed,
        "bars": len(dataset["bars"]),
        "models": checks,
        "promoted": False,
        "legacy_user_records_migrated": 0,
        "limitation": "No persistent legacy Project 81 records or private market dataset were found. These are fresh synthetic reference models, not reconstructed user models or live-trading approvals.",
    }
    write("manifest.json", manifest)
    print(canonical_json(manifest))


if __name__ == "__main__":
    main()
