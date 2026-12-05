"""Data-only inference artifacts; no pickle or executable model deserialization."""

import numpy as np

from .security import AgentError

SCHEMA = "trading-agent-predictor-v1"
SCHEMA_V2 = "trading-agent-predictor-v2"
_MAX_ENSEMBLE_DEPTH = 8


def _predict_artifact_impl(artifact: dict, rows, *, depth: int) -> np.ndarray:
    if depth > _MAX_ENSEMBLE_DEPTH:
        raise ValueError("Ensemble nesting depth exceeded")
    if not isinstance(artifact, dict):
        raise ValueError("Predictor artifact must be a dict")

    schema = artifact.get("schema")
    if schema not in {SCHEMA, SCHEMA_V2}:
        raise ValueError("Unsupported or incomplete predictor artifact")

    x_orig = np.asarray(rows, dtype=float)
    mean = np.asarray(artifact["mean"], dtype=float)
    scale = np.asarray(artifact["scale"], dtype=float)
    gain = float(artifact["gain"])

    valid_mean = mean.shape == (6,) if schema == SCHEMA else (mean.ndim == 1 and len(mean) >= 1)
    if (
        x_orig.ndim != 2
        or not 1 <= len(x_orig) <= 20_000
        or not valid_mean
        or scale.shape != mean.shape
        or x_orig.shape[1] != len(mean)
        or not np.isfinite(x_orig).all()
        or not np.isfinite(mean).all()
        or not np.isfinite(scale).all()
        or np.any(scale <= 0)
        or not np.isfinite(gain)
        or gain <= 0
    ):
        raise ValueError("Invalid predictor inputs or preprocessing")

    if schema == SCHEMA_V2:
        feature_version = artifact.get("feature_version")
        if feature_version is not None and feature_version not in {"v1", "v2"}:
            raise ValueError("Invalid feature_version")
        feature_names = artifact.get("feature_names")
        if feature_names is not None and (
            not isinstance(feature_names, (list, tuple))
            or len(feature_names) != len(mean)
            or not all(isinstance(name, str) and name for name in feature_names)
        ):
            raise ValueError("Invalid feature_names")

    x = (x_orig - mean) / scale
    weights = artifact["weights"]
    framework = artifact["framework"]
    if framework in {"sklearn_ridge", "sklearn_elastic_net"}:
        coef = np.asarray(weights["coef"], dtype=float)
        if coef.shape != mean.shape or not np.isfinite(coef).all():
            raise ValueError("Invalid linear model dimensions")
        raw = x @ coef + float(weights["intercept"])
    elif framework == "pytorch_mlp":
        # Preserve float32 arithmetic used by the trained PyTorch model.
        x = x.astype(np.float32)
        for i, layer in enumerate(weights["layers"]):
            w = np.asarray(layer["weight"], dtype=np.float32)
            b = np.asarray(layer["bias"], dtype=np.float32)
            if w.ndim != 2 or w.shape[1] != x.shape[1] or b.shape != (w.shape[0],):
                raise ValueError("Invalid MLP dimensions")
            x = x @ w.T + b
            if i < len(weights["layers"]) - 1:
                x = np.tanh(x)
        if x.shape[1] != 1:
            raise ValueError("Invalid MLP output")
        raw = x[:, 0]
    elif framework == "sklearn_hist_gbm":
        raw = np.full(len(x), float(weights["baseline"]), dtype=float)
        if not weights["trees"]:
            raise ValueError("Missing fitted trees")
        for tree in weights["trees"]:
            for i, row in enumerate(x):
                node_id = 0
                for _ in range(len(tree)):
                    node = tree[node_id]
                    if node["leaf"]:
                        raw[i] += float(node["value"])
                        break
                    feature = int(node["feature"])
                    if not 0 <= feature < len(mean):
                        raise ValueError("Invalid tree feature")
                    node_id = int(
                        node["left"] if row[feature] <= node["threshold"] else node["right"]
                    )
                    if not 0 <= node_id < len(tree):
                        raise ValueError("Invalid tree child")
                else:
                    raise ValueError("Cyclic or empty fitted tree")
    elif framework == "weighted_ensemble":
        components = weights["components"]
        if not isinstance(components, list) or not components:
            raise ValueError("Missing ensemble components")
        raw = np.zeros(len(x_orig), dtype=float)
        total_weight = 0.0
        for comp in components:
            w = float(comp["weight"])
            if not np.isfinite(w) or w < 0.0:
                raise ValueError("Invalid ensemble component weight")
            total_weight += w
            sig = _predict_artifact_impl(comp["artifact"], x_orig, depth=depth + 1)
            raw += w * sig
        if total_weight <= 0.0:
            raise ValueError("Ensemble component weights must sum to a positive value")
    else:
        raise ValueError("Unsupported predictor framework")

    signals = np.tanh(raw * gain)
    if not np.isfinite(signals).all():
        raise ValueError("Nonfinite model inference")
    return signals


def predict_artifact(artifact: dict, rows) -> np.ndarray:
    """Reload a complete predictor and return the evaluated bounded trading signals."""
    try:
        return _predict_artifact_impl(artifact, rows, depth=0)
    except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        raise AgentError("Invalid or incomplete predictor artifact or inputs") from exc
