"""Purged K-fold cross-validation and block-bootstrap uncertainty estimation."""

import math
from collections.abc import Callable

import numpy as np

from .security import AgentError


def purged_kfold_splits(
    n_samples: int,
    n_splits: int = 5,
    purge_bars: int = 2,
    embargo_bars: int = 2,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate chronological purged/embargoed K-fold (train_idx, test_idx) splits."""
    if n_splits < 2:
        raise AgentError("n_splits must be at least 2")
    if purge_bars < 0 or embargo_bars < 0:
        raise AgentError("purge_bars and embargo_bars must be non-negative")
    if n_samples < n_splits:
        raise AgentError("n_samples must be at least n_splits")

    all_idx = np.arange(n_samples, dtype=int)
    folds = np.array_split(all_idx, n_splits)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for test_idx in folds:
        test_start = int(test_idx[0])
        test_end = int(test_idx[-1])
        exclude_start = max(0, test_start - purge_bars)
        exclude_end = min(n_samples - 1, test_end + embargo_bars)

        train_mask = np.ones(n_samples, dtype=bool)
        train_mask[exclude_start : exclude_end + 1] = False
        train_idx = all_idx[train_mask]
        if len(train_idx) == 0 or len(test_idx) == 0:
            raise AgentError("Insufficient samples remaining after purge and embargo")
        splits.append((train_idx, test_idx))
    return splits


def bootstrap_sharpe_ci(
    returns: np.ndarray,
    *,
    n_boot: int = 200,
    block_size: int = 5,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict:
    """Estimate circular moving-block bootstrap confidence interval for annualized Sharpe."""
    if n_boot < 1:
        raise AgentError("n_boot must be at least 1")
    if block_size < 1:
        raise AgentError("block_size must be at least 1")
    if not (0.0 < alpha < 1.0):
        raise AgentError("alpha must lie strictly between 0 and 1")

    arr = np.asarray(returns, dtype=float)
    if arr.ndim != 1:
        raise AgentError("returns must be a 1D array")
    if not np.isfinite(arr).all():
        raise AgentError("returns must be finite")

    n = len(arr)
    if n < 2:
        return {"mean": 0.0, "low": 0.0, "high": 0.0, "std": 0.0}

    bs = min(block_size, n)
    n_blocks = int(math.ceil(n / bs))
    rng = np.random.default_rng(seed)

    # Sample circular contiguous blocks to preserve short-horizon autocorrelation.
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(bs, dtype=int)
    block_indices = (starts[:, :, None] + offsets[None, None, :]) % n
    samples = arr[block_indices.reshape(n_boot, n_blocks * bs)[:, :n]]

    stds = np.std(samples, axis=1, ddof=1)
    means = np.mean(samples, axis=1)
    sharpes = np.where(
        stds > 1e-12, (means / np.where(stds > 1e-12, stds, 1.0)) * math.sqrt(252.0), 0.0
    )

    return {
        "mean": float(np.mean(sharpes)),
        "low": float(np.quantile(sharpes, alpha / 2.0)),
        "high": float(np.quantile(sharpes, 1.0 - alpha / 2.0)),
        "std": float(np.std(sharpes, ddof=1)) if n_boot > 1 else 0.0,
    }


def evaluate_purged_cv(
    x: np.ndarray,
    y: np.ndarray,
    train_eval_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float | dict],
    *,
    n_splits: int = 4,
    purge_bars: int = 2,
    embargo_bars: int = 2,
) -> dict:
    """Run purged/embargoed K-fold CV and aggregate out-of-fold Sharpe statistics."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.ndim != 2 or y_arr.ndim != 1 or len(x_arr) != len(y_arr):
        raise AgentError("x must be 2D and aligned with 1D y")
    if not np.isfinite(x_arr).all() or not np.isfinite(y_arr).all():
        raise AgentError("x and y must be finite")

    splits = purged_kfold_splits(
        len(y_arr),
        n_splits=n_splits,
        purge_bars=purge_bars,
        embargo_bars=embargo_bars,
    )
    fold_sharpes: list[float] = []
    for train_idx, test_idx in splits:
        res = train_eval_fn(x_arr[train_idx], y_arr[train_idx], x_arr[test_idx], y_arr[test_idx])
        sr = float(res["sharpe"]) if isinstance(res, dict) else float(res)
        if not math.isfinite(sr):
            raise AgentError("Fold Sharpe must be finite")
        fold_sharpes.append(sr)

    folds = len(fold_sharpes)
    arr = np.asarray(fold_sharpes, dtype=float)
    return {
        "folds": folds,
        "fold_sharpes": fold_sharpes,
        "mean_sharpe": float(np.mean(arr)),
        "std_sharpe": float(np.std(arr, ddof=1)) if folds > 1 else 0.0,
        "min_sharpe": float(np.min(arr)),
        "positive_fold_ratio": float(np.sum(arr > 0.0) / folds),
    }
