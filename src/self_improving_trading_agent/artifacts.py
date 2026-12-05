"""Data-only inference artifacts; no pickle or executable model deserialization."""

import numpy as np

from .security import AgentError

SCHEMA = "trading-agent-predictor-v1"


def predict_artifact(artifact: dict, rows) -> np.ndarray:
    """Reload a complete predictor and return the evaluated bounded trading signals."""
    try:
        if artifact.get("schema") != SCHEMA:
            raise ValueError("Unsupported or incomplete predictor artifact")
        x = np.asarray(rows, dtype=float)
        mean = np.asarray(artifact["mean"], dtype=float)
        scale = np.asarray(artifact["scale"], dtype=float)
        gain = float(artifact["gain"])
        if (
            x.ndim != 2
            or not 1 <= len(x) <= 20_000
            or mean.shape != (6,)
            or scale.shape != mean.shape
            or x.shape[1] != len(mean)
            or not np.isfinite(x).all()
            or not np.isfinite(mean).all()
            or not np.isfinite(scale).all()
            or np.any(scale <= 0)
            or not np.isfinite(gain)
            or gain <= 0
        ):
            raise ValueError("Invalid predictor inputs or preprocessing")
        x = (x - mean) / scale
        weights = artifact["weights"]
        framework = artifact["framework"]
        if framework == "sklearn_ridge":
            coef = np.asarray(weights["coef"], dtype=float)
            if coef.shape != mean.shape:
                raise ValueError("Invalid ridge dimensions")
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
        else:
            raise ValueError("Unsupported predictor framework")
        signals = np.tanh(raw * gain)
        if not np.isfinite(signals).all():
            raise ValueError("Nonfinite model inference")
        return signals
    except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        raise AgentError("Invalid or incomplete predictor artifact or inputs") from exc
