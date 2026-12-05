"""Multi-asset universe alignment, shrinkage covariance, neutrality projection, and portfolio optimization."""

import math

import numpy as np
from pydantic import ValidationError

from .data import MarketBar
from .security import AgentError, sanitize_identifier
from .simulator import deflated_sharpe


def align_universe_bars(universe_bars: dict[str, list[dict]]) -> dict:
    """Validate and causally intersect OHLCV bars across >=2 symbols on sorted common timestamps."""
    if not isinstance(universe_bars, dict) or len(universe_bars) < 2:
        raise AgentError("At least 2 symbols are required in universe_bars")

    symbols = sorted(sanitize_identifier(sym, field="symbol") for sym in universe_bars)
    if len(set(symbols)) != len(universe_bars):
        raise AgentError("Duplicate symbols after identifier normalization")

    raw_by_sym = {sanitize_identifier(k, field="symbol"): v for k, v in universe_bars.items()}
    parsed_by_sym: dict[str, dict[str, MarketBar]] = {}

    for sym in symbols:
        bars = raw_by_sym[sym]
        if not isinstance(bars, list) or not bars:
            raise AgentError(f"Non-empty bar list required for symbol '{sym}'")
        by_ts: dict[str, MarketBar] = {}
        for raw in bars:
            try:
                bar = MarketBar.model_validate(raw)
            except ValidationError as exc:
                raise AgentError(f"Invalid market bar for symbol '{sym}'") from exc
            if bar.available_at > bar.timestamp:
                raise AgentError(f"Bar unavailable at close decision time for symbol '{sym}'")
            if bar.timestamp in by_ts:
                raise AgentError(f"Duplicate bar timestamp for symbol '{sym}'")
            by_ts[bar.timestamp] = bar
        parsed_by_sym[sym] = by_ts

    common_ts = sorted(set.intersection(*(set(m.keys()) for m in parsed_by_sym.values())))
    if len(common_ts) < 30:
        raise AgentError("At least 30 common timestamps required across universe")

    t_len = len(common_ts)
    n_sym = len(symbols)
    closes = np.empty((t_len, n_sym), dtype=float)
    volumes = np.empty((t_len, n_sym), dtype=float)

    for j, sym in enumerate(symbols):
        sym_map = parsed_by_sym[sym]
        for i, ts in enumerate(common_ts):
            bar = sym_map[ts]
            closes[i, j] = float(bar.close)
            volumes[i, j] = float(bar.volume)

    returns = np.diff(closes, axis=0) / closes[:-1]
    return {
        "symbols": symbols,
        "timestamps": common_ts,
        "closes": closes,
        "returns": returns,
        "volumes": volumes,
    }


def shrunk_covariance(returns_matrix: np.ndarray, *, shrinkage: float = 0.25) -> np.ndarray:
    """Compute diagonal-target Ledoit-Wolf-style shrinkage covariance guaranteed PSD."""
    arr = np.asarray(returns_matrix, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise AgentError("returns_matrix must be 2D with at least 2 observations and 1 asset")
    if not np.isfinite(arr).all():
        raise AgentError("returns_matrix must be finite")
    if not math.isfinite(shrinkage) or not (0.0 <= shrinkage <= 1.0):
        raise AgentError("shrinkage must lie in [0.0, 1.0]")

    sample_cov = np.atleast_2d(np.cov(arr, rowvar=False, ddof=1)).astype(float)
    sample_cov = 0.5 * (sample_cov + sample_cov.T)
    diag_target = np.diag(np.diag(sample_cov))
    cov = (1.0 - shrinkage) * sample_cov + shrinkage * diag_target
    cov = 0.5 * (cov + cov.T)

    eigvals, eigvecs = np.linalg.eigh(cov)
    if float(np.min(eigvals)) < 0.0:
        eigvals = np.maximum(eigvals, 0.0)
        cov = (eigvecs * eigvals) @ eigvecs.T
        cov = 0.5 * (cov + cov.T)
    return cov


def neutralize_weights(
    weights: np.ndarray,
    *,
    market_neutral: bool = True,
    factor_exposures: np.ndarray | None = None,
) -> np.ndarray:
    """Project portfolio weights orthogonal to dollar-neutral ones and optional factor exposures."""
    w = np.asarray(weights, dtype=float).copy()
    if w.ndim != 1 or len(w) == 0:
        raise AgentError("weights must be a non-empty 1D array")
    if not np.isfinite(w).all():
        raise AgentError("weights must be finite")

    n = len(w)
    cols: list[np.ndarray] = []
    if market_neutral:
        cols.append(np.ones(n, dtype=float))
    if factor_exposures is not None:
        fe = np.asarray(factor_exposures, dtype=float)
        if not np.isfinite(fe).all():
            raise AgentError("factor_exposures must be finite")
        if fe.ndim == 1:
            if len(fe) != n:
                raise AgentError("1D factor_exposures must align with weights length")
            cols.append(fe)
        elif fe.ndim == 2:
            if fe.shape[0] != n:
                raise AgentError("2D factor_exposures row count must match weights length")
            for col_idx in range(fe.shape[1]):
                cols.append(fe[:, col_idx])
        else:
            raise AgentError("factor_exposures must be 1D or 2D")

    if not cols:
        return w

    basis_mat = np.column_stack(cols)
    u_mat, s_vals, _ = np.linalg.svd(basis_mat, full_matrices=False)
    tol = 1e-10 * max(basis_mat.shape) * (float(s_vals[0]) if len(s_vals) > 0 else 1.0)
    active = u_mat[:, s_vals > tol]
    if active.shape[1] == 0:
        return w
    return w - active @ (active.T @ w)


def _project_l1_box(vec: np.ndarray, max_leverage: float, max_asset_weight: float) -> np.ndarray:
    """Exact Euclidean projection onto {w : |w_i| <= max_asset_weight, sum|w_i| <= max_leverage}."""
    clipped = np.clip(vec, -max_asset_weight, max_asset_weight)
    if float(np.sum(np.abs(clipped))) <= max_leverage + 1e-12:
        return clipped

    abs_v = np.abs(vec)
    lo = 0.0
    hi = float(np.max(abs_v))
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        s = float(np.sum(np.minimum(max_asset_weight, np.maximum(0.0, abs_v - mid))))
        if s > max_leverage:
            lo = mid
        else:
            hi = mid
    theta = hi
    mag = np.minimum(max_asset_weight, np.maximum(0.0, abs_v - theta))
    return np.sign(vec) * mag


def _project_feasible(
    vec: np.ndarray,
    *,
    max_leverage: float,
    max_asset_weight: float,
    market_neutral: bool,
    factor_exposures: np.ndarray | None,
) -> np.ndarray:
    """Project onto the intersection of box/L1-leverage constraints and neutrality subspace."""
    if not market_neutral and factor_exposures is None:
        return _project_l1_box(vec, max_leverage, max_asset_weight)

    x = vec.copy()
    p = np.zeros_like(vec)
    q = np.zeros_like(vec)
    for _ in range(25):
        y = _project_l1_box(x + p, max_leverage, max_asset_weight)
        p = x + p - y
        x = neutralize_weights(
            y + q,
            market_neutral=market_neutral,
            factor_exposures=factor_exposures,
        )
        q = y + q - x
        if (
            float(np.max(np.abs(x))) <= max_asset_weight + 1e-9
            and float(np.sum(np.abs(x))) <= max_leverage + 1e-9
            and float(np.max(np.abs(x - y))) < 1e-10
        ):
            break

    # Safety scaling preserves C^T x == 0 while guaranteeing hard box and L1 feasibility.
    max_abs = float(np.max(np.abs(x)))
    if max_abs > max_asset_weight:
        x = x * (max_asset_weight / max_abs)
    gross = float(np.sum(np.abs(x)))
    if gross > max_leverage:
        x = x * (max_leverage / gross)
    return x


def optimize_portfolio_weights(
    alpha_scores: np.ndarray,
    returns_history: np.ndarray,
    *,
    prev_weights: np.ndarray | None = None,
    max_leverage: float = 1.0,
    max_asset_weight: float = 0.35,
    risk_aversion: float = 2.0,
    turnover_penalty: float = 0.002,
    market_neutral: bool = True,
    factor_exposures: np.ndarray | None = None,
) -> dict:
    """Maximize risk-adjusted alpha minus L1 turnover penalty under leverage/box/neutrality constraints."""
    alpha = np.asarray(alpha_scores, dtype=float)
    ret_hist = np.asarray(returns_history, dtype=float)
    if alpha.ndim != 1 or len(alpha) == 0 or not np.isfinite(alpha).all():
        raise AgentError("alpha_scores must be a finite non-empty 1D array")
    n = len(alpha)
    if ret_hist.ndim != 2 or ret_hist.shape[1] != n or ret_hist.shape[0] < 2:
        raise AgentError("returns_history must be 2D aligned with alpha_scores and >= 2 rows")
    if not np.isfinite(ret_hist).all():
        raise AgentError("returns_history must be finite")

    if prev_weights is None:
        prev_w = np.zeros(n, dtype=float)
    else:
        prev_w = np.asarray(prev_weights, dtype=float)
        if prev_w.ndim != 1 or len(prev_w) != n or not np.isfinite(prev_w).all():
            raise AgentError("prev_weights must be finite 1D array matching alpha_scores")

    if not math.isfinite(max_leverage) or max_leverage <= 0.0:
        raise AgentError("max_leverage must be positive")
    if not math.isfinite(max_asset_weight) or max_asset_weight <= 0.0:
        raise AgentError("max_asset_weight must be positive")
    if not math.isfinite(risk_aversion) or risk_aversion < 0.0:
        raise AgentError("risk_aversion must be non-negative")
    if not math.isfinite(turnover_penalty) or turnover_penalty < 0.0:
        raise AgentError("turnover_penalty must be non-negative")

    sigma = shrunk_covariance(ret_hist)
    sigma_reg = sigma + 1e-8 * np.eye(n, dtype=float)
    max_eig = float(np.linalg.eigvalsh(sigma_reg)[-1])
    lip = max(1e-4, risk_aversion * max_eig)
    base_step = min(100.0, max(1e-2, 1.0 / lip))

    def _objective(w_vec: np.ndarray) -> float:
        quad = float(w_vec @ (sigma_reg @ w_vec))
        turn = float(np.sum(np.abs(w_vec - prev_w)))
        return float(w_vec @ alpha) - 0.5 * risk_aversion * quad - turnover_penalty * turn

    w = _project_feasible(
        prev_w,
        max_leverage=max_leverage,
        max_asset_weight=max_asset_weight,
        market_neutral=market_neutral,
        factor_exposures=factor_exposures,
    )
    obj = _objective(w)

    for _ in range(150):
        smooth_grad = alpha - risk_aversion * (sigma_reg @ w)
        diff = w - prev_w
        at_kink = np.abs(diff) <= 1e-9
        l1_subgrad = np.where(
            at_kink,
            np.clip(smooth_grad, -turnover_penalty, turnover_penalty),
            turnover_penalty * np.sign(diff),
        )
        grad = smooth_grad - l1_subgrad
        if float(np.linalg.norm(grad)) < 1e-12:
            break

        step = base_step
        accepted = False
        for _ in range(24):
            w_cand = _project_feasible(
                w + step * grad,
                max_leverage=max_leverage,
                max_asset_weight=max_asset_weight,
                market_neutral=market_neutral,
                factor_exposures=factor_exposures,
            )
            cand_obj = _objective(w_cand)
            if cand_obj > obj + 1e-12:
                delta_norm = float(np.linalg.norm(w_cand - w))
                w = w_cand
                obj = cand_obj
                accepted = True
                if delta_norm < 1e-8:
                    return {
                        "weights": [float(v) for v in w],
                        "gross_leverage": float(np.sum(np.abs(w))),
                        "net_exposure": float(np.sum(w)),
                        "expected_alpha": float(w @ alpha),
                        "est_vol": float(np.sqrt(max(0.0, float(w @ sigma @ w)))),
                        "turnover": float(np.sum(np.abs(w - prev_w))),
                    }
                break
            step *= 0.5
        if not accepted:
            break

    return {
        "weights": [float(v) for v in w],
        "gross_leverage": float(np.sum(np.abs(w))),
        "net_exposure": float(np.sum(w)),
        "expected_alpha": float(w @ alpha),
        "est_vol": float(np.sqrt(max(0.0, float(w @ sigma @ w)))),
        "turnover": float(np.sum(np.abs(w - prev_w))),
    }


def _align_signals(
    symbols: list[str],
    common_ts: list[str],
    universe_bars: dict[str, list[dict]],
    signals_by_symbol: dict[str, list[float]],
) -> np.ndarray:
    """Align per-symbol signal sequences to the common timestamp grid (length T or T-1)."""
    if not isinstance(signals_by_symbol, dict):
        raise AgentError("signals_by_symbol must be a dictionary")
    raw_by_sym = {sanitize_identifier(k, field="symbol"): v for k, v in signals_by_symbol.items()}
    bars_by_sym = {sanitize_identifier(k, field="symbol"): v for k, v in universe_bars.items()}

    t_len = len(common_ts)
    n_sym = len(symbols)
    sig_mat = np.empty((t_len - 1, n_sym), dtype=float)

    for j, sym in enumerate(symbols):
        if sym not in raw_by_sym:
            raise AgentError(f"Missing signals for universe symbol '{sym}'")
        vals = np.asarray(raw_by_sym[sym], dtype=float)
        if vals.ndim != 1 or not np.isfinite(vals).all():
            raise AgentError(f"Signals for symbol '{sym}' must be a finite 1D sequence")

        raw_bars = bars_by_sym[sym]
        if len(vals) == t_len:
            sig_mat[:, j] = vals[:-1]
        elif len(vals) == t_len - 1:
            sig_mat[:, j] = vals
        elif len(vals) == len(raw_bars):
            ts_to_sig = {
                MarketBar.model_validate(b).timestamp: float(v)
                for b, v in zip(raw_bars, vals, strict=True)
            }
            sig_mat[:, j] = [ts_to_sig[ts] for ts in common_ts[:-1]]
        else:
            raise AgentError(
                f"Signal length {len(vals)} for '{sym}' does not match aligned timestamps ({t_len} or {t_len - 1})"
            )
    return sig_mat


def evaluate_portfolio(
    universe_bars: dict[str, list[dict]],
    signals_by_symbol: dict[str, list[float]],
    *,
    lookback: int = 40,
    max_leverage: float = 1.0,
    max_asset_weight: float = 0.35,
    max_drawdown: float = 0.25,
    cost_bps: float = 2.0,
    impact_bps: float = 1.0,
    risk_aversion: float = 2.0,
    turnover_penalty: float = 0.002,
    market_neutral: bool = True,
) -> dict:
    """Run causal walk-forward multi-asset portfolio optimization with costs and drawdown kill switch."""
    if lookback < 5:
        raise AgentError("lookback must be at least 5")
    if not math.isfinite(max_drawdown) or not (0.0 < max_drawdown <= 0.99):
        raise AgentError("max_drawdown must lie in (0.0, 0.99]")
    if not math.isfinite(cost_bps) or cost_bps < 0.0:
        raise AgentError("cost_bps must be non-negative")
    if not math.isfinite(impact_bps) or impact_bps < 0.0:
        raise AgentError("impact_bps must be non-negative")

    aligned = align_universe_bars(universe_bars)
    symbols: list[str] = aligned["symbols"]
    common_ts: list[str] = aligned["timestamps"]
    returns: np.ndarray = aligned["returns"]

    if lookback >= len(returns):
        raise AgentError("Insufficient aligned bars after lookback")

    sig_mat = _align_signals(symbols, common_ts, universe_bars, signals_by_symbol)
    n_sym = len(symbols)
    prev_w = np.zeros(n_sym, dtype=float)
    equity = 1.0
    peak = 1.0
    killed = False
    kill_reason: str | None = None

    net_rets: list[float] = []
    turnovers: list[float] = []
    gross_leverages: list[float] = []
    net_exposures: list[float] = []
    equity_curve: list[float] = []

    for t in range(lookback, len(returns)):
        if killed:
            target_w = np.zeros(n_sym, dtype=float)
        else:
            ret_hist = returns[t - lookback : t]
            opt = optimize_portfolio_weights(
                sig_mat[t],
                ret_hist,
                prev_weights=prev_w,
                max_leverage=max_leverage,
                max_asset_weight=max_asset_weight,
                risk_aversion=risk_aversion,
                turnover_penalty=turnover_penalty,
                market_neutral=market_neutral,
            )
            target_w = np.asarray(opt["weights"], dtype=float)

        turnover = float(np.sum(np.abs(target_w - prev_w)))
        tx_cost = turnover * (cost_bps * 1e-4)
        impact_cost = (turnover**1.5) * (impact_bps * 1e-4)
        step_net = float(target_w @ returns[t]) - (tx_cost + impact_cost)

        equity = max(1e-6, equity * (1.0 + step_net))
        peak = max(peak, equity)
        dd = (peak - equity) / peak
        if dd > max_drawdown and not killed:
            killed = True
            kill_reason = "max_drawdown_breached"

        net_rets.append(step_net)
        turnovers.append(turnover)
        gross_leverages.append(float(np.sum(np.abs(target_w))))
        net_exposures.append(float(np.sum(target_w)))
        equity_curve.append(float(equity))
        # Target dollar holdings change with asset prices; fees reduce portfolio NAV.
        # The next rebalance must trade from these actual, drifted weights.
        prev_w = target_w * (1.0 + returns[t]) / max(1e-6, 1.0 + step_net)

    arr = np.asarray(net_rets, dtype=float)
    steps = len(arr)
    std_r = float(np.std(arr, ddof=1)) if steps > 1 else 0.0
    sharpe = (float(np.mean(arr)) / std_r) * math.sqrt(252.0) if std_r > 1e-12 else 0.0
    curve_with_start = np.asarray([1.0, *equity_curve], dtype=float)
    peaks = np.maximum.accumulate(curve_with_start)
    max_dd = float(np.max((peaks - curve_with_start) / np.maximum(peaks, 1e-12)))

    return {
        "symbols": symbols,
        "steps": steps,
        "sharpe": float(sharpe),
        "total_return": float(equity_curve[-1] - 1.0),
        "max_drawdown": max_dd,
        "avg_turnover": float(np.mean(turnovers)),
        "avg_gross_leverage": float(np.mean(gross_leverages)),
        "avg_net_exposure": float(np.mean(net_exposures)),
        "killed": killed,
        "kill_reason": kill_reason,
        "dsr": deflated_sharpe(arr, n_trials=1),
        "final_weights": {sym: float(w) for sym, w in zip(symbols, prev_w, strict=True)},
        "equity_curve": equity_curve,
    }
