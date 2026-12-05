"""Self-improving discovery, validation, holdout gating, promotion, and atomic rollback."""

import json
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNet, Ridge

from .artifacts import SCHEMA, SCHEMA_V2, predict_artifact
from .cv import evaluate_purged_cv
from .data import (
    FEATURE_NAMES_V1,
    FEATURE_NAMES_V2,
    CausalMarketDataset,
    compute_feature_matrix,
)
from .security import (
    AgentDatabase,
    AgentError,
    canonical_json,
    now_utc,
    sanitize_identifier,
    sanitize_text,
    sha256_hex,
)
from .simulator import RiskLimits, evaluate_strategy, run_stress_battery

V1_FEATURE_NAMES = FEATURE_NAMES_V1
V2_FEATURE_NAMES = FEATURE_NAMES_V2


def compute_causal_feature_row(bars: list, *, feature_version: str = "v1") -> list[float]:
    """Compute the latest strictly causal feature vector matching build_features_and_splits()."""
    if len(bars) < 2:
        n_feat = len(V2_FEATURE_NAMES) if feature_version == "v2" else len(V1_FEATURE_NAMES)
        return [0.0] * n_feat
    return compute_feature_matrix(bars[-64:], feature_version=feature_version)[-1].tolist()


def _build_splits_compat(
    dataset_data: dict, feature_version: str
) -> tuple[CausalMarketDataset, dict]:
    """Validate dataset and build causal splits, supporting both v1 and v2 feature sets."""
    ds_payload = dict(dataset_data)
    supports_fv = "feature_version" in CausalMarketDataset.model_fields
    if supports_fv:
        if "feature_version" not in ds_payload:
            ds_payload["feature_version"] = feature_version
        dataset = CausalMarketDataset.model_validate(ds_payload)
        splits = dataset.build_features_and_splits()
        splits.setdefault("feature_version", dataset.feature_version)
        return dataset, splits

    # Pre-merge fallback when data.py only supports v1
    ds_payload.pop("feature_version", None)
    dataset = CausalMarketDataset.model_validate(ds_payload)
    splits = dataset.build_features_and_splits()
    closes = np.array([b.close for b in dataset.bars], dtype=float)
    vols = np.array([b.volume for b in dataset.bars], dtype=float)
    start = 20
    m = len(splits["y_train"]) + len(splits["y_val"]) + len(splits["y_holdout"])
    tr_end = len(splits["y_train"])
    va_end = tr_end + len(splits["y_val"])
    ts_all = [b.timestamp for b in dataset.bars[start + 1 : -1]]
    vol_all = vols[start + 1 : -1]
    splits["timestamps_val"] = ts_all[tr_end:va_end]
    splits["timestamps_holdout"] = ts_all[va_end:]
    splits["volumes_val"] = vol_all[tr_end:va_end]
    splits["volumes_holdout"] = vol_all[va_end:]
    splits["feature_version"] = feature_version
    if feature_version == "v2":
        n = len(closes) - 1
        feats = np.zeros((n, 14), dtype=float)
        for t in range(n):
            feats[t] = compute_causal_feature_row(dataset.bars[: t + 2], feature_version="v2")
        x_all = feats[start:-1]
        if len(x_all) != m:
            raise AgentError("Feature alignment mismatch")
        splits["feature_names"] = list(V2_FEATURE_NAMES)
        splits["x_train"] = x_all[:tr_end]
        splits["x_val"] = x_all[tr_end:va_end]
        splits["x_holdout"] = x_all[va_end:]
    return dataset, splits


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
    max_rounds: int = Field(default=1, ge=1, le=5)
    min_cv_sharpe: float = Field(default=-10.0, ge=-10.0, le=5.0)
    min_positive_folds: float = Field(default=0.0, ge=0.0, le=1.0)
    feature_version: Literal["v1", "v2"] = Field(default="v1")
    multi_seed_count: int = Field(default=1, ge=1, le=5)
    idempotency_key: str | None = Field(default=None, max_length=128)
    parent_experiment_id: str | None = Field(default=None, max_length=64)
    hypothesis_note: str = Field(default="", max_length=512)


def _extract_hist_gbm_weights(model: HistGradientBoostingRegressor) -> dict:
    return {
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
    }


def _train_and_predict(
    kind: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    x_ho: np.ndarray,
    seed: int,
    params: dict | None = None,
) -> dict:
    """Train a candidate predictor strictly on training split and emit validation/holdout signals."""
    cfg_p = params or {}
    mean = np.mean(x_tr, axis=0)
    scale = np.where(np.std(x_tr, axis=0) > 1e-12, np.std(x_tr, axis=0), 1.0)
    x_tr_s = (x_tr - mean) / scale
    x_va_s = (x_va - mean) / scale
    x_ho_s = (x_ho - mean) / scale
    gain_mult = float(cfg_p.get("gain_mult", 1.0))

    if kind == "baseline_momentum":
        return {
            "framework": "rule_v1",
            "val_signals": np.sign(x_va[:, 1]) * 0.5,
            "holdout_signals": np.sign(x_ho[:, 1]) * 0.5,
            "weights": {"rule": "sign(mom5)*0.5"},
        }
    if kind.startswith("ridge"):
        alpha = float(cfg_p.get("alpha", 1.0))
        model = Ridge(alpha=alpha).fit(x_tr_s, y_tr)
        tr_pred = model.predict(x_tr_s)
        gain = gain_mult / max(float(np.std(tr_pred)), 1e-4)
        return {
            "framework": "sklearn_ridge",
            "train_signals": np.tanh(tr_pred * gain),
            "val_signals": np.tanh(model.predict(x_va_s) * gain),
            "holdout_signals": np.tanh(model.predict(x_ho_s) * gain),
            "weights": {"coef": model.coef_.tolist(), "intercept": float(model.intercept_)},
            "mean": mean.tolist(),
            "scale": scale.tolist(),
            "gain": gain,
        }
    if kind.startswith("elastic_net"):
        alpha = float(cfg_p.get("alpha", 0.005))
        l1_ratio = float(cfg_p.get("l1_ratio", 0.5))
        model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=2000, random_state=seed).fit(
            x_tr_s, y_tr
        )
        tr_pred = model.predict(x_tr_s)
        gain = gain_mult / max(float(np.std(tr_pred)), 1e-4)
        return {
            "framework": "sklearn_elastic_net",
            "train_signals": np.tanh(tr_pred * gain),
            "val_signals": np.tanh(model.predict(x_va_s) * gain),
            "holdout_signals": np.tanh(model.predict(x_ho_s) * gain),
            "weights": {"coef": model.coef_.tolist(), "intercept": float(model.intercept_)},
            "mean": mean.tolist(),
            "scale": scale.tolist(),
            "gain": gain,
        }
    if kind.startswith("hist_gbm"):
        max_iter = int(cfg_p.get("max_iter", 40))
        max_depth = int(cfg_p.get("max_depth", 3))
        learning_rate = float(cfg_p.get("learning_rate", 0.1))
        min_samples_leaf = int(cfg_p.get("min_samples_leaf", 20))
        l2_reg = float(cfg_p.get("l2_regularization", 0.0))
        model = HistGradientBoostingRegressor(
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=learning_rate,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_reg,
            random_state=seed,
        )
        model.fit(x_tr_s, y_tr)
        tr_pred = model.predict(x_tr_s)
        gain = gain_mult / max(float(np.std(tr_pred)), 1e-4)
        return {
            "framework": "sklearn_hist_gbm",
            "train_signals": np.tanh(tr_pred * gain),
            "val_signals": np.tanh(model.predict(x_va_s) * gain),
            "holdout_signals": np.tanh(model.predict(x_ho_s) * gain),
            "weights": _extract_hist_gbm_weights(model),
            "mean": mean.tolist(),
            "scale": scale.tolist(),
            "gain": gain,
        }
    if kind.startswith("pytorch_mlp"):
        hidden = int(cfg_p.get("hidden", 12))
        lr = float(cfg_p.get("lr", 0.02))
        epochs = int(cfg_p.get("epochs", 60))
        weight_decay = float(cfg_p.get("weight_decay", 0.0))
        torch.manual_seed(seed)
        net = torch.nn.Sequential(
            torch.nn.Linear(x_tr.shape[1], hidden),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden, 1),
        )
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
        tx = torch.tensor(x_tr_s, dtype=torch.float32)
        ty = torch.tensor(y_tr[:, None], dtype=torch.float32)
        for _ in range(epochs):
            opt.zero_grad()
            loss = torch.mean((net(tx) - ty) ** 2)
            loss.backward()
            opt.step()
        with torch.no_grad():
            tr_p = net(tx).squeeze(-1).numpy()
            gain = gain_mult / max(float(np.std(tr_p)), 1e-4)
            va_p = net(torch.tensor(x_va_s, dtype=torch.float32)).squeeze(-1).numpy()
            ho_p = net(torch.tensor(x_ho_s, dtype=torch.float32)).squeeze(-1).numpy()
        return {
            "framework": "pytorch_mlp",
            "train_signals": np.tanh(tr_p * gain),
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


def _build_artifact_dict(
    model_id: str,
    version: int,
    cand_obj: dict,
    *,
    feature_version: str,
    feature_names: list[str],
) -> dict:
    """Build portable JSON-serializable predictor artifact matching v1 or v2 schema."""
    n_features = len(cand_obj["mean"])
    use_v2 = (
        feature_version == "v2"
        or n_features != 6
        or cand_obj["framework"] in ("sklearn_elastic_net", "weighted_ensemble")
    )
    schema = SCHEMA_V2 if use_v2 else SCHEMA
    artifact = {
        "model_id": model_id,
        "version": version,
        "framework": cand_obj["framework"],
        "schema": schema,
        **{key: cand_obj[key] for key in ("weights", "mean", "scale", "gain")},
    }
    if use_v2:
        artifact["feature_version"] = feature_version
        artifact["feature_names"] = feature_names
    return artifact


def _build_weighted_ensemble(
    components: list[tuple[float, dict]],
    *,
    x_tr: np.ndarray,
    gain: float,
    feature_version: str,
    feature_names: list[str],
) -> dict:
    """Construct a portable weighted_ensemble candidate from already-fitted base candidates."""
    total_w = sum(w for w, _ in components)
    norm_comps = [(w / max(total_w, 1e-12), c) for w, c in components]
    mean = np.mean(x_tr, axis=0)
    scale = np.where(np.std(x_tr, axis=0) > 1e-12, np.std(x_tr, axis=0), 1.0)
    comp_entries = []
    tr_sum = np.zeros(len(x_tr), dtype=float)
    va_sum = np.zeros_like(norm_comps[0][1]["cand_obj"]["val_signals"], dtype=float)
    ho_sum = np.zeros_like(norm_comps[0][1]["cand_obj"]["holdout_signals"], dtype=float)
    for idx, (weight, entry) in enumerate(norm_comps):
        c_obj = entry["cand_obj"]
        sub_art = _build_artifact_dict(
            f"{entry['model_id']}_comp{idx}",
            1,
            c_obj,
            feature_version=feature_version,
            feature_names=feature_names,
        )
        comp_entries.append({"weight": float(weight), "artifact": sub_art})
        tr_sum += weight * c_obj["train_signals"]
        va_sum += weight * c_obj["val_signals"]
        ho_sum += weight * c_obj["holdout_signals"]
    return {
        "framework": "weighted_ensemble",
        "train_signals": np.tanh(tr_sum * gain),
        "val_signals": np.tanh(va_sum * gain),
        "holdout_signals": np.tanh(ho_sum * gain),
        "weights": {"components": comp_entries},
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "gain": float(gain),
    }


def _generate_refinement_specs(
    round_num: int,
    prev_entries: list[dict],
    evaluated_ids: set[str],
    cfg: LoopConfig,
    base_val_sharpe: float,
) -> list[dict]:
    """Diagnose weaknesses from previous round and propose concrete refined hypotheses."""
    specs: list[dict] = []
    any_overfit = any(
        (e["train_sharpe"] - e["val_metrics"]["sharpe"] > 0.5)
        or (e["cv_metrics"]["mean_sharpe"] < e["val_metrics"]["sharpe"] - 0.5)
        for e in prev_entries
    )
    any_high_turnover = any(
        e["val_metrics"]["avg_turnover"] > 0.45 or e["val_metrics"]["total_cost_drag"] > 0.02
        for e in prev_entries
    )
    any_stress_weak = any(
        e["stress_metrics"]["max_drawdown"] > cfg.max_stress_drawdown
        or e["stress_battery"]["any_killed"]
        for e in prev_entries
    )
    weak_sharpe = max(e["val_metrics"]["sharpe"] for e in prev_entries) < (
        base_val_sharpe + cfg.min_sharpe_improvement
    )

    if any_overfit and f"ridge_reg_r{round_num}" not in evaluated_ids:
        specs.append(
            {
                "model_id": f"ridge_reg_r{round_num}",
                "kind": "ridge_alpha",
                "params": {"alpha": 10.0 * round_num, "gain_mult": 0.85},
                "rationale": (
                    f"Round {round_num}: detected train/CV overfitting gap; "
                    f"increasing L2 penalty alpha={10.0 * round_num:.1f} and tempering gain."
                ),
            }
        )
    if any_high_turnover and f"elastic_net_sparse_r{round_num}" not in evaluated_ids:
        specs.append(
            {
                "model_id": f"elastic_net_sparse_r{round_num}",
                "kind": "elastic_net",
                "params": {"alpha": 0.02 * round_num, "l1_ratio": 0.7, "gain_mult": 0.75},
                "rationale": (
                    f"Round {round_num}: high turnover/cost drag observed; "
                    "applying sparse ElasticNet regularization with damped signal gain."
                ),
            }
        )
    if (any_overfit or weak_sharpe) and f"hist_gbm_tuned_r{round_num}" not in evaluated_ids:
        specs.append(
            {
                "model_id": f"hist_gbm_tuned_r{round_num}",
                "kind": "hist_gbm",
                "params": {
                    "max_iter": 50 + 10 * round_num,
                    "max_depth": 2,
                    "learning_rate": 0.05,
                    "min_samples_leaf": 25,
                    "l2_regularization": 1.0,
                    "gain_mult": 0.9,
                },
                "rationale": (
                    f"Round {round_num}: tuning shallower regularized HistGBM "
                    "(depth=2, lr=0.05, L2=1.0) to reduce variance and improve fold stability."
                ),
            }
        )
    if (weak_sharpe or any_stress_weak) and f"pytorch_mlp_reg_r{round_num}" not in evaluated_ids:
        specs.append(
            {
                "model_id": f"pytorch_mlp_reg_r{round_num}",
                "kind": "pytorch_mlp",
                "params": {
                    "hidden": 8,
                    "lr": 0.01,
                    "epochs": 80,
                    "weight_decay": 1e-3 * round_num,
                    "gain_mult": 0.8,
                },
                "rationale": (
                    f"Round {round_num}: applying weight-decayed compact PyTorch MLP "
                    "to control drawdown under stress shocks."
                ),
            }
        )

    # Always consider a volatility-targeted weighted ensemble of top-2 diverse round candidates
    sorted_prev = sorted(prev_entries, key=lambda e: e["val_metrics"]["sharpe"], reverse=True)
    ens_id = f"weighted_ensemble_r{round_num}"
    if len(sorted_prev) >= 2 and ens_id not in evaluated_ids:
        top1, top2 = sorted_prev[0], sorted_prev[1]
        gain = 0.75 if any_stress_weak else 0.95
        specs.append(
            {
                "model_id": ens_id,
                "kind": "weighted_ensemble",
                "components": [(0.6, top1), (0.4, top2)],
                "params": {"gain": gain},
                "rationale": (
                    f"Round {round_num}: combining top diverse candidates "
                    f"({top1['model_id']} 60% + {top2['model_id']} 40%, gain={gain}) "
                    "for variance reduction and stress resilience."
                ),
            }
        )
    return specs[:3]


class TradingAgentEngine:
    """Orchestrates discovery, causal validation, stress checks, promotion, and rollback."""

    def __init__(self, db: AgentDatabase):
        self.db = db

    @staticmethod
    def _table_exists(db, table_name: str) -> bool:
        row = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table_name,)
        ).fetchone()
        return row is not None

    def _evaluate_candidate(
        self,
        *,
        spec: dict,
        round_num: int,
        splits: dict,
        cfg: LoopConfig,
        n_trials: int,
        base_val: dict,
    ) -> dict:
        kind = spec["kind"]
        params = spec.get("params") or {}
        if kind == "weighted_ensemble":
            cand = _build_weighted_ensemble(
                spec["components"],
                x_tr=splits["x_train"],
                gain=float(params.get("gain", 0.9)),
                feature_version=cfg.feature_version,
                feature_names=splits["feature_names"],
            )
            seed_sharpes: list[float] = []
        else:
            cand = _train_and_predict(
                kind,
                splits["x_train"],
                splits["y_train"],
                splits["x_val"],
                splits["x_holdout"],
                cfg.seed,
                params=params,
            )
            seed_sharpes = []
            if cfg.multi_seed_count > 1:
                for s_offset in range(cfg.multi_seed_count):
                    s_cand = _train_and_predict(
                        kind,
                        splits["x_train"],
                        splits["y_train"],
                        splits["x_val"],
                        splits["x_holdout"],
                        cfg.seed + s_offset,
                        params=params,
                    )
                    s_eval = evaluate_strategy(
                        s_cand["val_signals"],
                        splits["y_val"],
                        cfg.risk_limits,
                        n_trials=1,
                        volumes=splits.get("volumes_val"),
                    )
                    seed_sharpes.append(float(s_eval["sharpe"]))

        if not seed_sharpes:
            s_eval = evaluate_strategy(
                cand["val_signals"],
                splits["y_val"],
                cfg.risk_limits,
                n_trials=1,
                volumes=splits.get("volumes_val"),
            )
            seed_sharpes = [float(s_eval["sharpe"])]

        seed_stability = {
            "count": len(seed_sharpes),
            "sharpes": seed_sharpes,
            "mean_sharpe": float(np.mean(seed_sharpes)),
            "std_sharpe": float(np.std(seed_sharpes, ddof=1)) if len(seed_sharpes) > 1 else 0.0,
        }

        train_m = evaluate_strategy(
            cand["train_signals"], splits["y_train"], cfg.risk_limits, n_trials=1
        )
        val_m = evaluate_strategy(
            cand["val_signals"],
            splits["y_val"],
            cfg.risk_limits,
            n_trials=n_trials,
            volumes=splits.get("volumes_val"),
        )
        stress_m = evaluate_strategy(
            cand["val_signals"],
            splits["y_val"],
            cfg.risk_limits,
            n_trials=n_trials,
            stress_cost_mult=2.5,
            stress_vol_mult=1.5,
            volumes=splits.get("volumes_val"),
        )
        stress_battery = run_stress_battery(
            cand["val_signals"],
            splits["y_val"],
            cfg.risk_limits,
            n_trials=n_trials,
            volumes=splits.get("volumes_val"),
        )

        if kind == "weighted_ensemble":
            cv_metrics = {
                "folds": 0,
                "fold_sharpes": [],
                "mean_sharpe": float(val_m["sharpe"]),
                "std_sharpe": 0.0,
                "min_sharpe": float(val_m["sharpe"]),
                "positive_fold_ratio": 1.0 if val_m["sharpe"] > 0.0 else 0.0,
            }
        else:

            def _cv_eval(x_tr_f, y_tr_f, x_te_f, y_te_f) -> float:
                if len(y_te_f) < 10:
                    return 0.0
                c_f = _train_and_predict(
                    kind, x_tr_f, y_tr_f, x_te_f, x_te_f, cfg.seed, params=params
                )
                return float(
                    evaluate_strategy(c_f["val_signals"], y_te_f, cfg.risk_limits, n_trials=1)[
                        "sharpe"
                    ]
                )

            cv_metrics = evaluate_purged_cv(
                splits["x_train"],
                splits["y_train"],
                _cv_eval,
                n_splits=4,
                purge_bars=2,
                embargo_bars=2,
            )

        val_gain = val_m["sharpe"] - base_val["sharpe"]
        val_ok = (
            val_gain >= cfg.min_sharpe_improvement
            and val_m["dsr"] >= cfg.min_dsr
            and not val_m["killed"]
            and val_m["risk_violations"] == 0
            and stress_m["max_drawdown"] <= cfg.max_stress_drawdown
            and not stress_m["killed"]
            and cv_metrics["mean_sharpe"] >= cfg.min_cv_sharpe
            and cv_metrics["positive_fold_ratio"] >= cfg.min_positive_folds
        )
        return {
            "model_id": spec["model_id"],
            "round_num": round_num,
            "framework": cand["framework"],
            "rationale": spec["rationale"],
            "params": params,
            "train_sharpe": float(train_m["sharpe"]),
            "val_metrics": val_m,
            "stress_metrics": stress_m,
            "stress_battery": stress_battery,
            "cv_metrics": cv_metrics,
            "seed_stability": seed_stability,
            "val_sharpe_gain": val_gain,
            "validation_passed": val_ok,
            "cand_obj": cand,
        }

    def run_improvement_loop(
        self, dataset_data: dict, config_data: dict, *, allow_promotion: bool = True
    ) -> dict:
        try:
            cfg = LoopConfig.model_validate(config_data)
            sanitize_identifier(cfg.experiment_id, field="experiment_id")
            sanitize_identifier(cfg.actor, field="actor")
            if cfg.parent_experiment_id is not None:
                sanitize_identifier(cfg.parent_experiment_id, field="parent_experiment_id")
            if cfg.idempotency_key is not None:
                sanitize_identifier(cfg.idempotency_key, field="idempotency_key", max_len=128)
            if cfg.hypothesis_note:
                sanitize_text(cfg.hypothesis_note)
            dataset, splits = _build_splits_compat(dataset_data, cfg.feature_version)
        except ValidationError as exc:
            raise AgentError("Invalid dataset or loop configuration") from exc
        holdout_sha = splits["holdout_sha256"]
        dataset_sha = splits["dataset_sha256"]

        # Check idempotency key and fail closed on duplicate experiment or reused holdout
        with self.db.transaction() as db:
            if cfg.idempotency_key is not None:
                prev_rows = db.execute(
                    "SELECT dataset_sha256, summary_json FROM experiments ORDER BY created_at DESC LIMIT 500"
                ).fetchall()
                for prev in prev_rows:
                    prev_sum = json.loads(prev["summary_json"])
                    if prev_sum.get("idempotency_key") == cfg.idempotency_key:
                        if prev["dataset_sha256"] != dataset_sha:
                            raise AgentError("Idempotency key conflict with different dataset")
                        return prev_sum

            if db.execute(
                "SELECT 1 FROM experiments WHERE experiment_id=?", (cfg.experiment_id,)
            ).fetchone():
                raise AgentError("Duplicate experiment_id")
            if db.execute(
                "SELECT 1 FROM claimed_holdouts WHERE holdout_sha256=?", (holdout_sha,)
            ).fetchone():
                raise AgentError("Untouched holdout split reuse forbidden")

        base = _train_and_predict(
            "baseline_momentum",
            splits["x_train"],
            splits["y_train"],
            splits["x_val"],
            splits["x_holdout"],
            cfg.seed,
        )
        base_val = evaluate_strategy(
            base["val_signals"],
            splits["y_val"],
            cfg.risk_limits,
            n_trials=1,
            volumes=splits.get("volumes_val"),
        )
        base_ho = evaluate_strategy(
            base["holdout_signals"],
            splits["y_holdout"],
            cfg.risk_limits,
            n_trials=1,
            volumes=splits.get("volumes_holdout"),
        )

        round1_names = (
            ["ridge_alpha", "hist_gbm", "pytorch_mlp"]
            if cfg.max_rounds == 1
            else ["ridge_alpha", "hist_gbm", "pytorch_mlp", "elastic_net"]
        )
        round1_specs = [
            {
                "model_id": name,
                "kind": name,
                "params": {},
                "rationale": f"Round 1 baseline candidate family '{name}' ({cfg.feature_version}).",
            }
            for name in round1_names
        ]

        all_entries: list[dict] = []
        evaluated_ids: set[str] = set()
        prev_entries: list[dict] = []
        n_trials = len(round1_specs)

        for round_num in range(1, cfg.max_rounds + 1):
            if round_num == 1:
                specs = round1_specs
            else:
                specs = _generate_refinement_specs(
                    round_num, prev_entries, evaluated_ids, cfg, base_val["sharpe"]
                )
                if not specs:
                    break
                n_trials += len(specs)

            round_entries = []
            for spec in specs:
                evaluated_ids.add(spec["model_id"])
                entry = self._evaluate_candidate(
                    spec=spec,
                    round_num=round_num,
                    splits=splits,
                    cfg=cfg,
                    n_trials=n_trials,
                    base_val=base_val,
                )
                round_entries.append(entry)
                all_entries.append(entry)
            prev_entries = round_entries

        # Re-compute DSR with final cumulative n_trials across all rounds for multiple-testing rigor
        best = None
        trials: list[dict] = []
        hypotheses: list[dict] = []
        for idx, entry in enumerate(all_entries, start=1):
            if n_trials > len(round1_specs):
                final_val_m = evaluate_strategy(
                    entry["cand_obj"]["val_signals"],
                    splits["y_val"],
                    cfg.risk_limits,
                    n_trials=n_trials,
                    volumes=splits.get("volumes_val"),
                )
                entry["val_metrics"] = final_val_m
                val_gain = final_val_m["sharpe"] - base_val["sharpe"]
                entry["val_sharpe_gain"] = val_gain
                entry["validation_passed"] = (
                    val_gain >= cfg.min_sharpe_improvement
                    and final_val_m["dsr"] >= cfg.min_dsr
                    and not final_val_m["killed"]
                    and final_val_m["risk_violations"] == 0
                    and entry["stress_metrics"]["max_drawdown"] <= cfg.max_stress_drawdown
                    and not entry["stress_metrics"]["killed"]
                    and entry["cv_metrics"]["mean_sharpe"] >= cfg.min_cv_sharpe
                    and entry["cv_metrics"]["positive_fold_ratio"] >= cfg.min_positive_folds
                )

            if entry["validation_passed"] and (
                best is None or entry["val_metrics"]["sharpe"] > best["val_metrics"]["sharpe"]
            ):
                best = entry

            trials.append({k: v for k, v in entry.items() if k != "cand_obj"})
            hypotheses.append(
                {
                    "hypothesis_id": f"{cfg.experiment_id}:r{entry['round_num']}:{idx}",
                    "experiment_id": cfg.experiment_id,
                    "round_num": entry["round_num"],
                    "parent_experiment_id": cfg.parent_experiment_id,
                    "model_id": entry["model_id"],
                    "rationale": (
                        f"{entry['rationale']} {cfg.hypothesis_note}".strip()
                        if cfg.hypothesis_note
                        else entry["rationale"]
                    ),
                    "params": entry["params"],
                    "outcome": "passed_validation"
                    if entry["validation_passed"]
                    else "rejected_validation",
                }
            )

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
                volumes=splits.get("volumes_holdout"),
                return_curve=True,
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
        created_ts = now_utc()
        with self.db.transaction() as db:
            db.execute(
                "INSERT INTO claimed_holdouts VALUES (?,?,?)",
                (holdout_sha, cfg.experiment_id, created_ts),
            )
            if best is not None:
                row = db.execute(
                    "SELECT COALESCE(MAX(version), 0) FROM models WHERE model_id=?",
                    (best["model_id"],),
                ).fetchone()
                selected_ver = int(row[0]) + 1
                artifact = _build_artifact_dict(
                    best["model_id"],
                    selected_ver,
                    best["cand_obj"],
                    feature_version=cfg.feature_version,
                    feature_names=splits["feature_names"],
                )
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
                        "stress_battery": best["stress_battery"],
                        "cv": best["cv_metrics"],
                        "seed_stability": best["seed_stability"],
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
                        created_ts,
                    ),
                )
                if promoted:
                    db.execute(
                        "INSERT INTO deployments(model_id, version, reason, actor, activated_at) VALUES (?,?,?,?,?)",
                        (best["model_id"], selected_ver, cfg.experiment_id, cfg.actor, created_ts),
                    )
            for h in hypotheses:
                if best is not None and h["model_id"] == best["model_id"]:
                    h["outcome"] = (
                        "promoted"
                        if promoted
                        else ("validated" if acceptance_passed else "rejected_holdout")
                    )
            if self._table_exists(db, "hypotheses"):
                for h in hypotheses:
                    db.execute(
                        "INSERT INTO hypotheses(hypothesis_id, experiment_id, round_num, parent_experiment_id, model_id, rationale, params_json, outcome, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                        (
                            h["hypothesis_id"],
                            h["experiment_id"],
                            h["round_num"],
                            h["parent_experiment_id"],
                            h["model_id"],
                            h["rationale"],
                            canonical_json(h["params"]),
                            h["outcome"],
                            created_ts,
                        ),
                    )
            summary = {
                "experiment_id": cfg.experiment_id,
                "parent_experiment_id": cfg.parent_experiment_id,
                "idempotency_key": cfg.idempotency_key,
                "feature_version": cfg.feature_version,
                "rounds_executed": max((t["round_num"] for t in trials), default=1),
                "total_trials": n_trials,
                "baseline_val": base_val,
                "baseline_holdout": base_ho,
                "trials": trials,
                "hypotheses": hypotheses,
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
                    dataset_sha,
                    holdout_sha,
                    selected_id,
                    selected_ver,
                    int(promoted),
                    canonical_json(summary),
                    created_ts,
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
                    "rounds": summary["rounds_executed"],
                    "feature_version": cfg.feature_version,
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

    def list_experiments(self, limit: int = 50) -> dict:
        """List recent experiments with summary metadata."""
        lim = max(1, min(int(limit), 500))
        with self.db.transaction() as db:
            rows = db.execute(
                "SELECT experiment_id, dataset_sha256, holdout_sha256, selected_model, selected_version, promoted, summary_json, created_at FROM experiments ORDER BY created_at DESC LIMIT ?",
                (lim,),
            ).fetchall()
        results = []
        for r in rows:
            summary = json.loads(r["summary_json"])
            results.append(
                {
                    "experiment_id": r["experiment_id"],
                    "dataset_sha256": r["dataset_sha256"],
                    "holdout_sha256": r["holdout_sha256"],
                    "selected_model": r["selected_model"],
                    "selected_version": r["selected_version"],
                    "promoted": bool(r["promoted"]),
                    "feature_version": summary.get("feature_version", "v1"),
                    "rounds_executed": summary.get("rounds_executed", 1),
                    "total_trials": summary.get("total_trials", len(summary.get("trials", []))),
                    "created_at": r["created_at"],
                }
            )
        return {"experiments": results}

    def get_hypotheses(self, experiment_id: str | None = None) -> dict:
        """Return recorded improvement hypotheses, optionally filtered by experiment_id."""
        if experiment_id is not None:
            sanitize_identifier(experiment_id, field="experiment_id")
        with self.db.transaction() as db:
            if self._table_exists(db, "hypotheses"):
                if experiment_id is not None:
                    rows = db.execute(
                        "SELECT * FROM hypotheses WHERE experiment_id=? ORDER BY round_num ASC, hypothesis_id ASC",
                        (experiment_id,),
                    ).fetchall()
                else:
                    rows = db.execute(
                        "SELECT * FROM hypotheses ORDER BY created_at DESC, round_num ASC LIMIT 500"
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
            # Fallback if hypotheses table does not exist yet
            if experiment_id is not None:
                rows = db.execute(
                    "SELECT summary_json FROM experiments WHERE experiment_id=?", (experiment_id,)
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT summary_json FROM experiments ORDER BY created_at DESC LIMIT 100"
                ).fetchall()
            hyps: list[dict] = []
            for r in rows:
                hyps.extend(json.loads(r["summary_json"]).get("hypotheses", []))
            return {"hypotheses": hyps}

    def promote(
        self, model_id: str, version: int, *, actor: str = "admin", reason: str = "manual"
    ) -> dict:
        sanitize_identifier(model_id, field="model_id")
        sanitize_identifier(actor, field="actor")
        sanitize_text(reason)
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
        sanitize_identifier(actor, field="actor")
        sanitize_text(reason)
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
        mean = artifact.get("mean")
        n_features = len(mean) if isinstance(mean, list) and len(mean) >= 1 else 6
        predict_artifact(artifact, np.zeros((1, n_features)))
        return artifact

    def predict(self, model_id: str, version: int, rows) -> list[float]:
        """Reload checksum-verified model state and infer without retraining."""
        sanitize_identifier(model_id, field="model_id")
        with self.db.transaction() as db:
            row = db.execute(
                "SELECT * FROM models WHERE model_id=? AND version=?", (model_id, version)
            ).fetchone()
            artifact = self._checked_artifact(row)
        expected_features = len(artifact["mean"])
        try:
            arr = np.asarray(rows, dtype=float)
        except (ValueError, TypeError) as exc:
            raise AgentError("Invalid feature rows for prediction") from exc
        if arr.ndim != 2 or arr.shape[1] != expected_features:
            raise AgentError(
                f"Feature count mismatch: expected {expected_features} features, got {arr.shape[1] if arr.ndim == 2 else 'non-2d'}"
            )
        return predict_artifact(artifact, arr).tolist()

    def get_experiment(self, experiment_id: str) -> dict:
        sanitize_identifier(experiment_id, field="experiment_id")
        with self.db.transaction() as db:
            row = db.execute(
                "SELECT summary_json FROM experiments WHERE experiment_id=?", (experiment_id,)
            ).fetchone()
            if not row:
                raise AgentError("Experiment not found")
            return json.loads(row[0])
