"""Self-improving discovery, validation, holdout gating, promotion, and atomic rollback."""

import json

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from .artifacts import SCHEMA, predict_artifact
from .data import CausalMarketDataset
from .security import AgentDatabase, AgentError, canonical_json, now_utc, sha256_hex
from .simulator import RiskLimits, evaluate_strategy


class LoopConfig(BaseModel):
    """Predeclared acceptance thresholds and candidate families for the improvement loop."""

    model_config = ConfigDict(extra="forbid")
    experiment_id: str = Field(min_length=1, max_length=64)
    actor: str = Field(default="researcher", min_length=1, max_length=64)
    min_sharpe_improvement: float = Field(default=0.10, ge=0.0, le=5.0)
    min_holdout_sharpe: float = Field(default=0.0, ge=-2.0, le=5.0)
    min_dsr: float = Field(default=0.80, ge=0.0, le=1.0)
    max_stress_drawdown: float = Field(default=0.25, gt=0.01, le=0.95)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    risk_limits: RiskLimits = Field(default_factory=RiskLimits)


def _train_and_predict(
    kind: str, x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, x_ho: np.ndarray, seed: int
) -> dict:
    mean = np.mean(x_tr, axis=0)
    scale = np.where(np.std(x_tr, axis=0) > 1e-12, np.std(x_tr, axis=0), 1.0)
    x_tr_s = (x_tr - mean) / scale
    x_va_s = (x_va - mean) / scale
    x_ho_s = (x_ho - mean) / scale

    if kind == "baseline_momentum":
        # Fixed non-adaptive baseline: sign of 5-day trailing return (feature idx 1)
        return {
            "framework": "rule_v1",
            "val_signals": np.sign(x_va[:, 1]) * 0.5,
            "holdout_signals": np.sign(x_ho[:, 1]) * 0.5,
            "weights": {"rule": "sign(mom5)*0.5"},
        }
    if kind == "ridge_alpha":
        model = Ridge(alpha=1.0).fit(x_tr_s, y_tr)
        gain = 1.0 / max(float(np.std(model.predict(x_tr_s))), 1e-4)
        return {
            "framework": "sklearn_ridge",
            "val_signals": np.tanh(model.predict(x_va_s) * gain),
            "holdout_signals": np.tanh(model.predict(x_ho_s) * gain),
            "weights": {"coef": model.coef_.tolist(), "intercept": float(model.intercept_)},
            "mean": mean.tolist(),
            "scale": scale.tolist(),
            "gain": gain,
        }
    if kind == "hist_gbm":
        model = HistGradientBoostingRegressor(max_iter=40, max_depth=3, random_state=seed)
        model.fit(x_tr_s, y_tr)
        gain = 1.0 / max(float(np.std(model.predict(x_tr_s))), 1e-4)
        return {
            "framework": "sklearn_hist_gbm",
            "val_signals": np.tanh(model.predict(x_va_s) * gain),
            "holdout_signals": np.tanh(model.predict(x_ho_s) * gain),
            "weights": {
                "baseline": float(model._baseline_prediction[0, 0]),
                "trees": [
                    [
                        {
                            "leaf": bool(n["is_leaf"]),
                            "value": float(n["value"]),
                            "feature": int(n["feature_idx"]),
                            "threshold": float(n["num_threshold"]),
                            "left": int(n["left"]),
                            "right": int(n["right"]),
                        }
                        for n in predictors[0].nodes
                    ]
                    for predictors in model._predictors
                ],
            },
            "mean": mean.tolist(),
            "scale": scale.tolist(),
            "gain": gain,
        }
    if kind == "pytorch_mlp":
        torch.manual_seed(seed)
        net = torch.nn.Sequential(
            torch.nn.Linear(x_tr.shape[1], 12),
            torch.nn.Tanh(),
            torch.nn.Linear(12, 1),
        )
        opt = torch.optim.Adam(net.parameters(), lr=0.02)
        tx = torch.tensor(x_tr_s, dtype=torch.float32)
        ty = torch.tensor(y_tr[:, None], dtype=torch.float32)
        for _ in range(60):
            opt.zero_grad()
            loss = torch.mean((net(tx) - ty) ** 2)
            loss.backward()
            opt.step()
        with torch.no_grad():
            tr_p = net(tx).squeeze(-1).numpy()
            gain = 1.0 / max(float(np.std(tr_p)), 1e-4)
            va_p = net(torch.tensor(x_va_s, dtype=torch.float32)).squeeze(-1).numpy()
            ho_p = net(torch.tensor(x_ho_s, dtype=torch.float32)).squeeze(-1).numpy()
        return {
            "framework": "pytorch_mlp",
            "val_signals": np.tanh(va_p * gain),
            "holdout_signals": np.tanh(ho_p * gain),
            "weights": {
                "layers": [
                    {
                        "weight": net[i].weight.detach().tolist(),
                        "bias": net[i].bias.detach().tolist(),
                    }
                    for i in (0, 2)
                ],
            },
            "mean": mean.tolist(),
            "scale": scale.tolist(),
            "gain": gain,
        }
    raise AgentError(f"Unknown candidate type '{kind}'")


class TradingAgentEngine:
    """Orchestrates discovery, causal validation, stress checks, promotion, and rollback."""

    def __init__(self, db: AgentDatabase):
        self.db = db

    def run_improvement_loop(
        self, dataset_data: dict, config_data: dict, *, allow_promotion: bool = True
    ) -> dict:
        try:
            dataset = CausalMarketDataset.model_validate(dataset_data)
            cfg = LoopConfig.model_validate(config_data)
        except ValidationError as exc:
            raise AgentError("Invalid dataset or loop configuration") from exc
        splits = dataset.build_features_and_splits()
        holdout_sha = splits["holdout_sha256"]

        # Fail closed on duplicate experiment or reused untouched holdout digest
        with self.db.transaction() as db:
            if db.execute(
                "SELECT 1 FROM experiments WHERE experiment_id=?", (cfg.experiment_id,)
            ).fetchone():
                raise AgentError("Duplicate experiment_id")
            if db.execute(
                "SELECT 1 FROM claimed_holdouts WHERE holdout_sha256=?", (holdout_sha,)
            ).fetchone():
                raise AgentError("Untouched holdout split reuse forbidden")

        candidate_names = ["ridge_alpha", "hist_gbm", "pytorch_mlp"]
        n_trials = len(candidate_names)
        base = _train_and_predict(
            "baseline_momentum",
            splits["x_train"],
            splits["y_train"],
            splits["x_val"],
            splits["x_holdout"],
            cfg.seed,
        )
        base_val = evaluate_strategy(
            base["val_signals"], splits["y_val"], cfg.risk_limits, n_trials=1
        )
        base_ho = evaluate_strategy(
            base["holdout_signals"], splits["y_holdout"], cfg.risk_limits, n_trials=1
        )

        trials = []
        best = None
        for name in candidate_names:
            cand = _train_and_predict(
                name,
                splits["x_train"],
                splits["y_train"],
                splits["x_val"],
                splits["x_holdout"],
                cfg.seed,
            )
            val_m = evaluate_strategy(
                cand["val_signals"], splits["y_val"], cfg.risk_limits, n_trials=n_trials
            )
            stress_m = evaluate_strategy(
                cand["val_signals"],
                splits["y_val"],
                cfg.risk_limits,
                n_trials=n_trials,
                stress_cost_mult=2.5,
                stress_vol_mult=1.5,
            )
            val_gain = val_m["sharpe"] - base_val["sharpe"]
            val_ok = (
                val_gain >= cfg.min_sharpe_improvement
                and val_m["dsr"] >= cfg.min_dsr
                and not val_m["killed"]
                and val_m["risk_violations"] == 0
                and stress_m["max_drawdown"] <= cfg.max_stress_drawdown
                and not stress_m["killed"]
            )
            entry = {
                "model_id": name,
                "framework": cand["framework"],
                "val_metrics": val_m,
                "stress_metrics": stress_m,
                "val_sharpe_gain": val_gain,
                "validation_passed": val_ok,
                "cand_obj": cand,
            }
            trials.append({k: v for k, v in entry.items() if k != "cand_obj"})
            if val_ok and (best is None or val_m["sharpe"] > best["val_metrics"]["sharpe"]):
                best = entry

        promoted = False
        selected_id = None
        selected_ver = None
        holdout_eval = None
        rejection_reason = None

        if best is None:
            rejection_reason = "no_candidate_passed_validation_and_stress_gates"
        else:
            # Evaluate the single validation-selected candidate once on the untouched holdout
            holdout_eval = evaluate_strategy(
                best["cand_obj"]["holdout_signals"],
                splits["y_holdout"],
                cfg.risk_limits,
                n_trials=n_trials,
            )
            if (
                holdout_eval["sharpe"] >= cfg.min_holdout_sharpe
                and not holdout_eval["killed"]
                and holdout_eval["risk_violations"] == 0
            ):
                promoted = True
                selected_id = best["model_id"]
            else:
                rejection_reason = "failed_untouched_holdout_gate"

        acceptance_passed = promoted
        promoted = acceptance_passed and allow_promotion
        with self.db.transaction() as db:
            db.execute(
                "INSERT INTO claimed_holdouts VALUES (?,?,?)",
                (holdout_sha, cfg.experiment_id, now_utc()),
            )
            if best is not None:
                row = db.execute(
                    "SELECT COALESCE(MAX(version), 0) FROM models WHERE model_id=?",
                    (best["model_id"],),
                ).fetchone()
                selected_ver = int(row[0]) + 1
                artifact = {
                    "model_id": best["model_id"],
                    "version": selected_ver,
                    "framework": best["framework"],
                    "schema": SCHEMA,
                    **{key: best["cand_obj"][key] for key in ("weights", "mean", "scale", "gain")},
                }
                # Activation uses the same durable predictor a fresh process reloads.
                for partition in ("val", "holdout"):
                    restored = predict_artifact(artifact, splits[f"x_{partition}"])
                    if not np.allclose(
                        restored, best["cand_obj"][f"{partition}_signals"], atol=1e-5, rtol=1e-5
                    ):
                        raise AgentError("Persisted predictor differs from evaluated model")
                art_str = canonical_json(artifact)
                art_sha = sha256_hex(art_str.encode())
                metrics_str = canonical_json(
                    {
                        "val": best["val_metrics"],
                        "stress": best["stress_metrics"],
                        "holdout": holdout_eval,
                    }
                )
                status = (
                    "active" if promoted else ("validated" if acceptance_passed else "rejected")
                )
                db.execute(
                    "INSERT INTO models VALUES (?,?,?,?,?,?,?,?)",
                    (
                        best["model_id"],
                        selected_ver,
                        best["framework"],
                        art_sha,
                        metrics_str,
                        art_str,
                        status,
                        now_utc(),
                    ),
                )
                if promoted:
                    db.execute(
                        "INSERT INTO deployments(model_id, version, reason, actor, activated_at) VALUES (?,?,?,?,?)",
                        (best["model_id"], selected_ver, cfg.experiment_id, cfg.actor, now_utc()),
                    )
            summary = {
                "experiment_id": cfg.experiment_id,
                "baseline_val": base_val,
                "baseline_holdout": base_ho,
                "trials": trials,
                "holdout_eval": holdout_eval,
                "promoted": promoted,
                "acceptance_passed": acceptance_passed,
                "rejection_reason": rejection_reason,
                "selected_model": selected_id,
                "selected_version": selected_ver,
            }
            db.execute(
                "INSERT INTO experiments VALUES (?,?,?,?,?,?,?,?)",
                (
                    cfg.experiment_id,
                    splits["dataset_sha256"],
                    holdout_sha,
                    selected_id,
                    selected_ver,
                    int(promoted),
                    canonical_json(summary),
                    now_utc(),
                ),
            )
            self.db.append_audit(
                db,
                actor=cfg.actor,
                action="run_improvement_loop",
                detail={
                    "experiment_id": cfg.experiment_id,
                    "promoted": promoted,
                    "selected_model": selected_id,
                    "selected_version": selected_ver,
                },
            )
            return summary

    def list_models(self) -> dict:
        with self.db.transaction() as db:
            rows = [
                {
                    "model_id": r["model_id"],
                    "version": r["version"],
                    "framework": r["framework"],
                    "artifact_sha256": r["artifact_sha256"],
                    "status": r["status"],
                    "created_at": r["created_at"],
                }
                for r in db.execute("SELECT * FROM models ORDER BY created_at DESC")
            ]
            active = db.execute(
                "SELECT model_id, version, reason, actor, activated_at FROM deployments ORDER BY deployment_id DESC LIMIT 1"
            ).fetchone()
        return {"models": rows, "active_deployment": dict(active) if active else None}

    def promote(
        self, model_id: str, version: int, *, actor: str = "admin", reason: str = "manual"
    ) -> dict:
        with self.db.transaction() as db:
            row = db.execute(
                "SELECT * FROM models WHERE model_id=? AND version=?", (model_id, version)
            ).fetchone()
            if not row:
                raise AgentError("Model version not found")
            if row["status"] == "rejected":
                raise AgentError("Cannot promote a candidate that failed acceptance gates")
            self._checked_artifact(row)
            db.execute(
                "UPDATE models SET status='active' WHERE model_id=? AND version=?",
                (model_id, version),
            )
            db.execute(
                "INSERT INTO deployments(model_id, version, reason, actor, activated_at) VALUES (?,?,?,?,?)",
                (model_id, version, reason, actor, now_utc()),
            )
            self.db.append_audit(
                db, actor=actor, action="promote", detail={"model_id": model_id, "version": version}
            )
        return {"promoted": True, "model_id": model_id, "version": version}

    def rollback(self, *, actor: str = "admin", reason: str = "operator_rollback") -> dict:
        with self.db.transaction() as db:
            deploys = db.execute(
                "SELECT deployment_id, model_id, version FROM deployments ORDER BY deployment_id DESC LIMIT 2"
            ).fetchall()
            if len(deploys) < 2:
                raise AgentError("No previous deployment available for rollback")
            prev = deploys[1]
            row = db.execute(
                "SELECT * FROM models WHERE model_id=? AND version=?",
                (prev["model_id"], prev["version"]),
            ).fetchone()
            self._checked_artifact(row)
            db.execute(
                "INSERT INTO deployments(model_id, version, reason, actor, activated_at) VALUES (?,?,?,?,?)",
                (prev["model_id"], prev["version"], reason, actor, now_utc()),
            )
            self.db.append_audit(
                db,
                actor=actor,
                action="rollback",
                detail={"restored_model": prev["model_id"], "restored_version": prev["version"]},
            )
        return {
            "rolled_back": True,
            "active_model": prev["model_id"],
            "active_version": prev["version"],
        }

    @staticmethod
    def _checked_artifact(row) -> dict:
        if row is None or sha256_hex(row["artifact_json"].encode()) != row["artifact_sha256"]:
            raise AgentError("Model artifact integrity failure")
        artifact = json.loads(row["artifact_json"])
        predict_artifact(artifact, np.zeros((1, 6)))
        return artifact

    def predict(self, model_id: str, version: int, rows) -> list[float]:
        """Reload checksum-verified model state and infer without retraining."""
        with self.db.transaction() as db:
            row = db.execute(
                "SELECT * FROM models WHERE model_id=? AND version=?", (model_id, version)
            ).fetchone()
            artifact = self._checked_artifact(row)
        return predict_artifact(artifact, rows).tolist()

    def get_experiment(self, experiment_id: str) -> dict:
        with self.db.transaction() as db:
            row = db.execute(
                "SELECT summary_json FROM experiments WHERE experiment_id=?", (experiment_id,)
            ).fetchone()
            if not row:
                raise AgentError("Experiment not found")
            return json.loads(row[0])
