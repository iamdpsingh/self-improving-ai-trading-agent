"""Self-improving discovery, validation, holdout gating, promotion, and atomic rollback."""

import json
import math
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNet, Ridge

from .artifacts import SCHEMA, SCHEMA_V2, predict_artifact
from .cv import combinatorial_purged_cv, evaluate_purged_cv, rolling_walk_forward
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
    """Validate dataset and build causal splits for v1 and v2 feature sets."""
    ds_payload = dict(dataset_data)
    if "feature_version" not in ds_payload:
        ds_payload["feature_version"] = feature_version
    dataset = CausalMarketDataset.model_validate(ds_payload)
    splits = dataset.build_features_and_splits()
    splits.setdefault("feature_version", dataset.feature_version)
    return dataset, splits


_ALLOWED_CANDIDATE_FAMILIES = {
    "ridge_alpha",
    "elastic_net",
    "hist_gbm",
    "pytorch_mlp",
    "temporal_attention",
}


class LoopConfig(BaseModel):
    """Predeclared acceptance thresholds and candidate families for the improvement loop."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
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
    candidate_families: list[str] | None = Field(default=None)
    enable_cpcv: bool = Field(default=False)
    max_pbo: float = Field(default=0.50, ge=0.0, le=1.0)
    idempotency_key: str | None = Field(default=None, max_length=128)
    parent_experiment_id: str | None = Field(default=None, max_length=64)
    hypothesis_note: str = Field(default="", max_length=512)

    @field_validator("candidate_families")
    @classmethod
    def validate_candidate_families(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("candidate_families must not be empty")
        for fam in value:
            if not isinstance(fam, str) or fam not in _ALLOWED_CANDIDATE_FAMILIES:
                raise ValueError(f"Unsupported candidate family '{fam}'")
        return value


class _TemporalAttentionPolicy(torch.nn.Module):
    """Compact deterministic causal feature-token self-attention + residual gated FFN policy."""

    def __init__(self, n_features: int, d_model: int = 8, d_ff: int = 16):
        super().__init__()
        self.embed_w = torch.nn.Parameter(torch.randn(d_model) * 0.1)
        self.embed_b = torch.nn.Parameter(torch.zeros(d_model))
        self.pos_emb = torch.nn.Parameter(torch.randn(n_features, d_model) * 0.05)
        self.q_proj = torch.nn.Linear(d_model, d_model)
        self.k_proj = torch.nn.Linear(d_model, d_model)
        self.v_proj = torch.nn.Linear(d_model, d_model)
        self.o_proj = torch.nn.Linear(d_model, d_model)
        self.ff1 = torch.nn.Linear(d_model, d_ff)
        self.ff2 = torch.nn.Linear(d_ff, d_model)
        self.head_w = torch.nn.Parameter(torch.randn(d_model) * 0.1)
        self.head_b = torch.nn.Parameter(torch.zeros(()))
        mask = torch.triu(torch.ones(n_features, n_features, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.unsqueeze(-1) * self.embed_w + self.embed_b + self.pos_emb
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        scores = scores.masked_fill(self.causal_mask.unsqueeze(0), -1e9)
        attn = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn, v)
        h1 = h + self.o_proj(context)
        gated = torch.nn.functional.silu(self.ff1(h1))
        h2 = h1 + self.ff2(gated)
        pooled = h2.mean(dim=1)
        return torch.matmul(pooled, self.head_w) + self.head_b


def _run_cpcv(
    x: np.ndarray,
    y: np.ndarray,
    train_eval_fn,
    *,
    n_splits: int = 6,
    n_test_groups: int = 2,
    purge_bars: int = 2,
    embargo_bars: int = 2,
) -> dict:
    """Run Bailey-Borwein-Lopez de Prado-Zhu CPCV across purged/embargoed splits."""
    return combinatorial_purged_cv(
        x,
        y,
        train_eval_fn,
        n_splits=n_splits,
        n_test_groups=n_test_groups,
        purge_bars=purge_bars,
        embargo_bars=embargo_bars,
    )


def _run_walk_forward_cv(
    x: np.ndarray,
    y: np.ndarray,
    train_predict_fn,
    *,
    train_window: int = 80,
    test_window: int = 20,
    step_size: int | None = None,
    expanding: bool = True,
    limits: RiskLimits | None = None,
) -> dict:
    """Run causal expanding/rolling walk-forward cross-validation."""
    return rolling_walk_forward(
        x,
        y,
        train_predict_fn,
        train_window=train_window,
        test_window=test_window,
        step_size=step_size,
        expanding=expanding,
        limits=limits,
    )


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
    if kind.startswith("temporal_attention"):
        d_model = int(cfg_p.get("d_model", 8))
        d_ff = int(cfg_p.get("d_ff", 16))
        lr = float(cfg_p.get("lr", 0.005))
        epochs = int(cfg_p.get("epochs", 50))
        weight_decay = float(cfg_p.get("weight_decay", 1e-4))
        torch.manual_seed(seed)
        net = _TemporalAttentionPolicy(x_tr.shape[1], d_model=d_model, d_ff=d_ff)
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
        tx = torch.tensor(x_tr_s, dtype=torch.float32)
        ty = torch.tensor(y_tr, dtype=torch.float32)
        for _ in range(epochs):
            opt.zero_grad()
            loss = torch.mean((net(tx) - ty) ** 2)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            tr_p = net(tx).numpy()
            gain = gain_mult / max(float(np.std(tr_p)), 1e-4)
            va_p = net(torch.tensor(x_va_s, dtype=torch.float32)).numpy()
            ho_p = net(torch.tensor(x_ho_s, dtype=torch.float32)).numpy()
        return {
            "framework": "pytorch_temporal_attention",
            "train_signals": np.tanh(tr_p * gain),
            "val_signals": np.tanh(va_p * gain),
            "holdout_signals": np.tanh(ho_p * gain),
            "weights": {
                "embed_w": net.embed_w.detach().tolist(),
                "embed_b": net.embed_b.detach().tolist(),
                "pos_emb": net.pos_emb.detach().tolist(),
                "wq": net.q_proj.weight.detach().tolist(),
                "bq": net.q_proj.bias.detach().tolist(),
                "wk": net.k_proj.weight.detach().tolist(),
                "bk": net.k_proj.bias.detach().tolist(),
                "wv": net.v_proj.weight.detach().tolist(),
                "bv": net.v_proj.bias.detach().tolist(),
                "wo": net.o_proj.weight.detach().tolist(),
                "bo": net.o_proj.bias.detach().tolist(),
                "ff1_w": net.ff1.weight.detach().tolist(),
                "ff1_b": net.ff1.bias.detach().tolist(),
                "ff2_w": net.ff2.weight.detach().tolist(),
                "ff2_b": net.ff2.bias.detach().tolist(),
                "head_w": net.head_w.detach().tolist(),
                "head_b": float(net.head_b.detach().item()),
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
        or cand_obj["framework"]
        in ("sklearn_elastic_net", "weighted_ensemble", "pytorch_temporal_attention")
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


def _fit_candidate_spec(
    spec, x_train, y_train, x_val, x_holdout, seed, *, feature_version, feature_names
):
    """Refit a fixed candidate recipe, including every nested ensemble constituent."""
    if spec["kind"] != "weighted_ensemble":
        return _train_and_predict(
            spec["kind"], x_train, y_train, x_val, x_holdout, seed, params=spec.get("params")
        )
    components = []
    for idx, (weight, child) in enumerate(spec["components"]):
        candidate = _fit_candidate_spec(
            child,
            x_train,
            y_train,
            x_val,
            x_holdout,
            seed,
            feature_version=feature_version,
            feature_names=feature_names,
        )
        components.append((weight, {"model_id": f"component_{idx}", "cand_obj": candidate}))
    return _build_weighted_ensemble(
        components,
        x_tr=x_train,
        gain=float(spec.get("params", {}).get("gain", 0.9)),
        feature_version=feature_version,
        feature_names=feature_names,
    )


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
    ens_spec = None
    if len(sorted_prev) >= 2 and ens_id not in evaluated_ids:
        top1, top2 = sorted_prev[0], sorted_prev[1]
        gain = 0.75 if any_stress_weak else 0.95
        ens_spec = {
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
    if round_num == 2 and "temporal_attention" not in evaluated_ids:
        ta_spec = {
            "model_id": "temporal_attention",
            "kind": "temporal_attention",
            "params": {"d_model": 8, "d_ff": 16, "epochs": 50, "lr": 0.005, "gain_mult": 0.9},
            "rationale": (
                f"Round {round_num}: exploring causal feature-token self-attention "
                "(d_model=8, d_ff=16) for cross-feature sequence conditioning."
            ),
        }
        selected = [ta_spec, *specs[:2]]
        if ens_spec is not None:
            selected.append(ens_spec)
        return selected
    if ens_spec is not None:
        return [*specs[:2], ens_spec]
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

        fit_spec = {"kind": kind, "params": params}
        if kind == "weighted_ensemble":
            fit_spec["components"] = [
                [
                    weight,
                    entry.get("fit_spec")
                    or {
                        "kind": entry.get("kind", entry["model_id"]),
                        "params": entry.get("params", {}),
                    },
                ]
                for weight, entry in spec["components"]
            ]

        def _cv_eval(x_tr_f, y_tr_f, x_te_f, y_te_f) -> float:
            if len(y_te_f) < 10:
                return 0.0
            fitted = _fit_candidate_spec(
                fit_spec,
                x_tr_f,
                y_tr_f,
                x_te_f,
                x_te_f,
                cfg.seed,
                feature_version=cfg.feature_version,
                feature_names=splits["feature_names"],
            )
            return float(
                evaluate_strategy(fitted["val_signals"], y_te_f, cfg.risk_limits, n_trials=1)[
                    "sharpe"
                ]
            )

        cv_metrics = evaluate_purged_cv(
            splits["x_train"], splits["y_train"], _cv_eval, n_splits=4, purge_bars=2, embargo_bars=2
        )
        cpcv_metrics = None
        if cfg.enable_cpcv:
            n_tr = len(splits["y_train"])
            cpcv_metrics = _run_cpcv(
                splits["x_train"],
                splits["y_train"],
                _cv_eval,
                n_splits=6 if n_tr >= 48 else 4,
                n_test_groups=2 if n_tr >= 48 else 1,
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
            and stress_battery["all_passed"]
            and stress_battery["worst_drawdown"] <= cfg.max_stress_drawdown
            and cv_metrics["mean_sharpe"] >= cfg.min_cv_sharpe
            and cv_metrics["positive_fold_ratio"] >= cfg.min_positive_folds
            and (cpcv_metrics is None or cpcv_metrics["pbo"] <= cfg.max_pbo)
        )
        out = {
            "model_id": spec["model_id"],
            "fit_spec": fit_spec,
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
        if cpcv_metrics is not None:
            out["cpcv_metrics"] = cpcv_metrics
        return out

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

        if cfg.candidate_families is not None:
            round1_names = list(dict.fromkeys(cfg.candidate_families))
        else:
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
                    and entry["stress_battery"]["all_passed"]
                    and entry["stress_battery"]["worst_drawdown"] <= cfg.max_stress_drawdown
                    and entry["cv_metrics"]["mean_sharpe"] >= cfg.min_cv_sharpe
                    and entry["cv_metrics"]["positive_fold_ratio"] >= cfg.min_positive_folds
                    and (not cfg.enable_cpcv or entry["cpcv_metrics"]["pbo"] <= cfg.max_pbo)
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
                metrics_payload = {
                    "val": best["val_metrics"],
                    "stress": best["stress_metrics"],
                    "stress_battery": best["stress_battery"],
                    "cv": best["cv_metrics"],
                    "seed_stability": best["seed_stability"],
                    "holdout": holdout_eval,
                }
                if "cpcv_metrics" in best:
                    metrics_payload["cpcv"] = best["cpcv_metrics"]
                metrics_str = canonical_json(metrics_payload)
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
            if cfg.enable_cpcv:
                if best is not None:
                    summary["cpcv_metrics"] = best["cpcv_metrics"]
                elif all_entries:
                    top_entry = max(all_entries, key=lambda e: e["val_metrics"]["sharpe"])
                    summary["cpcv_metrics"] = top_entry["cpcv_metrics"]
                else:
                    summary["cpcv_metrics"] = None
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

    def run_walk_forward(
        self,
        dataset_data: dict,
        config_data: dict,
        *,
        train_window: int = 80,
        test_window: int = 20,
        expanding: bool = True,
        model_kind: str = "ridge_alpha",
    ) -> dict:
        """Execute causal rolling/expanding walk-forward retraining across sequential OOS windows."""
        if (
            isinstance(train_window, bool)
            or not isinstance(train_window, int)
            or train_window < 20
            or isinstance(test_window, bool)
            or not isinstance(test_window, int)
            or test_window < 5
        ):
            raise AgentError("Invalid walk-forward window parameters")
        if model_kind not in _ALLOWED_CANDIDATE_FAMILIES and model_kind != "baseline_momentum":
            raise AgentError(f"Unknown candidate type '{model_kind}'")

        cfg_dict = dict(config_data or {})
        feature_version = cfg_dict.get(
            "feature_version",
            dataset_data.get("feature_version", "v1") if isinstance(dataset_data, dict) else "v1",
        )
        if feature_version not in ("v1", "v2"):
            raise AgentError("Invalid feature_version")
        seed = int(cfg_dict.get("seed", 42))
        params = dict(cfg_dict.get("params") or {})
        try:
            limits_raw = cfg_dict.get("risk_limits")
            limits = (
                RiskLimits.model_validate(limits_raw) if limits_raw is not None else RiskLimits()
            )
            _, splits = _build_splits_compat(dataset_data, feature_version)
        except ValidationError as exc:
            raise AgentError("Invalid dataset or walk-forward configuration") from exc

        x_all = np.vstack([splits["x_train"], splits["x_val"], splits["x_holdout"]])
        y_all = np.concatenate([splits["y_train"], splits["y_val"], splits["y_holdout"]])
        if len(y_all) < train_window + test_window:
            raise AgentError("Insufficient dataset rows for walk-forward window")

        def _train_predict(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray) -> np.ndarray:
            cand = _train_and_predict(model_kind, x_tr, y_tr, x_te, x_te, seed, params=params)
            return np.asarray(cand["val_signals"], dtype=float)

        wf_res = _run_walk_forward_cv(
            x_all,
            y_all,
            _train_predict,
            train_window=train_window,
            test_window=test_window,
            expanding=expanding,
            limits=limits,
        )
        return {
            **wf_res,
            "model_kind": model_kind,
            "feature_version": feature_version,
            "expanding": bool(expanding),
            "train_window": train_window,
            "test_window": test_window,
        }
