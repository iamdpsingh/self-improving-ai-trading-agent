"""Purged K-fold, combinatorial purged CV, walk-forward validation, and block-bootstrap CI."""

import math
from collections.abc import Callable
from itertools import combinations

import numpy as np

from .security import AgentError
from .simulator import evaluate_strategy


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


def _validate_xy(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.ndim != 2 or y_arr.ndim != 1 or len(x_arr) != len(y_arr):
        raise AgentError("x must be 2D and aligned with 1D y")
    if not np.isfinite(x_arr).all() or not np.isfinite(y_arr).all():
        raise AgentError("x and y must be finite")
    return x_arr, y_arr


def _annualized_sharpe(returns: np.ndarray) -> float:
    n = len(returns)
    if n < 2:
        return 0.0
    std = float(np.std(returns, ddof=1))
    if std <= 1e-12:
        return 0.0
    return float((float(np.mean(returns)) / std) * math.sqrt(252.0))


def combinatorial_purged_cv(
    x: np.ndarray,
    y: np.ndarray,
    train_eval_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float | dict],
    *,
    n_splits: int = 6,
    n_test_groups: int = 2,
    purge_bars: int = 2,
    embargo_bars: int = 2,
) -> dict:
    """Run Bailey-Borwein-Lopez de Prado-Zhu (2016) CPCV across C(n_splits, n_test_groups) splits."""
    x_arr, y_arr = _validate_xy(x, y)
    n_samples = len(y_arr)
    if n_splits < 2:
        raise AgentError("n_splits must be at least 2")
    if n_test_groups < 1 or n_test_groups >= n_splits:
        raise AgentError("n_test_groups must satisfy 1 <= n_test_groups < n_splits")
    if purge_bars < 0 or embargo_bars < 0:
        raise AgentError("purge_bars and embargo_bars must be non-negative")
    if n_samples < n_splits:
        raise AgentError("n_samples must be at least n_splits")

    all_idx = np.arange(n_samples, dtype=int)
    groups = np.array_split(all_idx, n_splits)

    oos_sharpes: list[float] = []
    overfit_flags: list[bool] = []
    mode: str | None = None

    for test_group_ids in combinations(range(n_splits), n_test_groups):
        train_mask = np.ones(n_samples, dtype=bool)
        test_parts: list[np.ndarray] = []
        for g_id in test_group_ids:
            g_idx = groups[g_id]
            test_parts.append(g_idx)
            g_start = int(g_idx[0])
            g_end = int(g_idx[-1])
            exclude_start = max(0, g_start - purge_bars)
            exclude_end = min(n_samples - 1, g_end + embargo_bars)
            train_mask[exclude_start : exclude_end + 1] = False

        train_idx = all_idx[train_mask]
        test_idx = np.concatenate(test_parts)
        if len(train_idx) == 0 or len(test_idx) == 0:
            raise AgentError("Insufficient samples remaining after purge and embargo")

        res = train_eval_fn(x_arr[train_idx], y_arr[train_idx], x_arr[test_idx], y_arr[test_idx])
        if isinstance(res, dict) and "is_sharpes" in res and "oos_sharpes" in res:
            if mode == "single":
                raise AgentError("Inconsistent train_eval_fn return format across CPCV splits")
            mode = "multi"
            is_arr = np.asarray(res["is_sharpes"], dtype=float)
            oos_arr = np.asarray(res["oos_sharpes"], dtype=float)
            if (
                is_arr.ndim != 1
                or oos_arr.ndim != 1
                or len(is_arr) == 0
                or len(is_arr) != len(oos_arr)
                or not np.isfinite(is_arr).all()
                or not np.isfinite(oos_arr).all()
            ):
                raise AgentError("CPCV is_sharpes and oos_sharpes must be aligned finite 1D lists")
            best_idx = int(np.argmax(is_arr))
            selected_oos = float(oos_arr[best_idx])
            median_oos = float(np.median(oos_arr))
            oos_sharpes.append(selected_oos)
            overfit_flags.append(selected_oos < median_oos)
        else:
            if mode == "multi":
                raise AgentError("Inconsistent train_eval_fn return format across CPCV splits")
            mode = "single"
            sr = float(res["sharpe"]) if isinstance(res, dict) else float(res)
            if not math.isfinite(sr):
                raise AgentError("CPCV combination Sharpe must be finite")
            oos_sharpes.append(sr)

    n_combinations = len(oos_sharpes)
    arr = np.asarray(oos_sharpes, dtype=float)
    pbo = (
        float(np.mean(overfit_flags))
        if mode == "multi"
        else float(np.sum(arr <= 0.0) / n_combinations)
    )
    return {
        "n_splits": int(n_splits),
        "n_test_groups": int(n_test_groups),
        "n_combinations": n_combinations,
        "oos_sharpes": oos_sharpes,
        "mean_oos_sharpe": float(np.mean(arr)),
        "median_oos_sharpe": float(np.median(arr)),
        "min_oos_sharpe": float(np.min(arr)),
        "pbo": pbo,
        "positive_combination_ratio": float(np.sum(arr > 0.0) / n_combinations),
    }


def _simple_net_returns(signals: np.ndarray, returns: np.ndarray, limits=None) -> np.ndarray:
    if limits is None:
        return signals * returns
    clipped = np.clip(signals, -limits.max_leverage, limits.max_leverage)
    prev = np.concatenate([[0.0], clipped[:-1]])
    turnover = np.abs(clipped - prev)
    tx = turnover * ((limits.cost_bps + 0.5 * limits.spread_bps) * 1e-4)
    return clipped * returns - tx


def rolling_walk_forward(
    x: np.ndarray,
    y: np.ndarray,
    train_predict_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    *,
    train_window: int = 80,
    test_window: int = 20,
    step_size: int | None = None,
    expanding: bool = True,
    limits=None,
) -> dict:
    """Evaluate sequential causal walk-forward windows and stitch out-of-sample performance."""
    x_arr, y_arr = _validate_xy(x, y)
    n_samples = len(y_arr)
    if train_window < 10:
        raise AgentError("train_window must be at least 10")
    if test_window < 1:
        raise AgentError("test_window must be at least 1")
    step = test_window if step_size is None else int(step_size)
    if step < 1:
        raise AgentError("step_size must be at least 1")
    if n_samples < train_window + test_window:
        raise AgentError("Insufficient samples for rolling walk-forward evaluation")

    window_sharpes: list[float] = []
    stitched_sigs: list[np.ndarray] = []
    stitched_y: list[np.ndarray] = []

    test_start = train_window
    while test_start + test_window <= n_samples:
        tr_start = 0 if expanding else test_start - train_window
        test_end = test_start + test_window
        x_tr, y_tr = x_arr[tr_start:test_start], y_arr[tr_start:test_start]
        x_te, y_te = x_arr[test_start:test_end], y_arr[test_start:test_end]

        sigs = np.asarray(train_predict_fn(x_tr, y_tr, x_te), dtype=float)
        if sigs.ndim != 1 or len(sigs) != len(y_te) or not np.isfinite(sigs).all():
            raise AgentError(
                "train_predict_fn must return finite 1D signals aligned to test_window"
            )

        if limits is not None and len(y_te) >= 10:
            win_sr = float(evaluate_strategy(sigs, y_te, limits)["sharpe"])
        else:
            win_rets = _simple_net_returns(sigs, y_te, limits=limits)
            win_sr = _annualized_sharpe(win_rets)
        window_sharpes.append(win_sr)

        keep = min(step, len(y_te))
        stitched_sigs.append(sigs[:keep])
        stitched_y.append(y_te[:keep])
        test_start += step

    all_sigs = np.concatenate(stitched_sigs)
    all_y = np.concatenate(stitched_y)
    if limits is not None and len(all_y) >= 10:
        stitched_eval = evaluate_strategy(all_sigs, all_y, limits)
        stitched_sharpe = float(stitched_eval["sharpe"])
        stitched_total_return = float(stitched_eval["total_return"])
        stitched_max_drawdown = float(stitched_eval["max_drawdown"])
    else:
        net = _simple_net_returns(all_sigs, all_y, limits=limits)
        stitched_sharpe = _annualized_sharpe(net)
        cum = np.cumprod(1.0 + net)
        peaks = np.maximum.accumulate(np.concatenate([[1.0], cum]))
        curve = np.concatenate([[1.0], cum])
        stitched_total_return = float(cum[-1] - 1.0)
        stitched_max_drawdown = float(np.max((peaks - curve) / np.maximum(peaks, 1e-12)))

    mean_window_sharpe = float(np.mean(window_sharpes))
    degradation_ratio = (
        float(stitched_sharpe / mean_window_sharpe) if mean_window_sharpe > 1e-9 else 0.0
    )
    return {
        "windows": len(window_sharpes),
        "window_sharpes": window_sharpes,
        "stitched_sharpe": stitched_sharpe,
        "stitched_total_return": stitched_total_return,
        "stitched_max_drawdown": stitched_max_drawdown,
        "degradation_ratio": degradation_ratio,
        "mean_window_sharpe": mean_window_sharpe,
    }
