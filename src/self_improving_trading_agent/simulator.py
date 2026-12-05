"""Realistic paper-trading simulator with independent RiskLimits, costs, stress, and DSR."""

import math

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import kurtosis, norm, skew


class RiskLimits(BaseModel):
    """Independent deterministic risk boundaries enforced outside adaptive policies."""

    model_config = ConfigDict(extra="forbid")
    max_leverage: float = Field(default=1.0, gt=0.0, le=5.0)
    max_drawdown: float = Field(default=0.20, gt=0.01, le=0.95)
    max_daily_turnover: float = Field(default=2.0, gt=0.0, le=10.0)
    cost_bps: float = Field(default=2.0, ge=0.0, le=100.0)
    impact_bps: float = Field(default=1.0, ge=0.0, le=100.0)


def deflated_sharpe(returns: np.ndarray, *, n_trials: int) -> float:
    """Compute Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio."""
    if len(returns) < 10:
        return 0.0
    std = float(np.std(returns, ddof=1))
    if std <= 1e-12:
        return 0.0
    sr = float(np.mean(returns)) / std
    g3 = float(skew(returns, bias=False))
    g4 = float(kurtosis(returns, fisher=False, bias=False))
    euler = 0.5772156649
    if n_trials <= 1:
        sr_bench = 0.0
    else:
        z1 = norm.ppf(1.0 - 1.0 / n_trials)
        z2 = norm.ppf(1.0 - 1.0 / (n_trials * math.e))
        sr_bench = ((1.0 - euler) * z1 + euler * z2) / math.sqrt(len(returns) - 1)
    denom = max(1e-12, 1.0 - g3 * sr + ((g4 - 1.0) / 4.0) * (sr**2))
    z_stat = (sr - sr_bench) * math.sqrt(len(returns) - 1) / math.sqrt(denom)
    return float(norm.cdf(z_stat))


def evaluate_strategy(
    raw_signals: np.ndarray,
    forward_returns: np.ndarray,
    limits: RiskLimits,
    *,
    n_trials: int = 1,
    stress_cost_mult: float = 1.0,
    stress_vol_mult: float = 1.0,
) -> dict:
    """Simulate positions through independent RiskLimits with 1-step lag, impact, and kill switch."""
    sig = np.asarray(raw_signals, dtype=float)
    ret = np.asarray(forward_returns, dtype=float) * stress_vol_mult
    if len(sig) != len(ret) or len(sig) < 10:
        raise ValueError("Aligned signal and return vectors (>= 10) required")

    equity = 1.0
    peak = 1.0
    prev_pos = 0.0
    killed = False
    kill_reason = None
    violations = 0
    net_rets = []
    turnovers = []

    for s_val, r_val in zip(sig, ret, strict=True):
        if killed:
            target = 0.0
        else:
            if not math.isfinite(s_val):
                violations += 1
                target = 0.0
            else:
                clipped = float(np.clip(s_val, -limits.max_leverage, limits.max_leverage))
                if abs(clipped - s_val) > 1e-9:
                    violations += 1
                delta = clipped - prev_pos
                if abs(delta) > limits.max_daily_turnover:
                    clipped = prev_pos + math.copysign(limits.max_daily_turnover, delta)
                    violations += 1
                target = clipped

        turnover = abs(target - prev_pos)
        tx = turnover * ((limits.cost_bps * stress_cost_mult) * 1e-4) + (
            (turnover**1.5) * (limits.impact_bps * stress_cost_mult) * 1e-4
        )
        step_net = target * float(r_val) - tx
        equity = max(1e-6, equity * (1.0 + step_net))
        peak = max(peak, equity)
        dd = (peak - equity) / peak
        if dd > limits.max_drawdown and not killed:
            killed = True
            kill_reason = "max_drawdown_breached"
            violations += 1
        net_rets.append(step_net)
        turnovers.append(turnover)
        prev_pos = target

    arr = np.asarray(net_rets, dtype=float)
    mean_r = float(np.mean(arr))
    std_r = float(np.std(arr, ddof=1))
    sharpe = (mean_r / std_r) * math.sqrt(252.0) if std_r > 1e-12 else 0.0
    cum = np.cumprod(1.0 + arr)
    peaks = np.maximum.accumulate(cum)
    max_dd = float(np.max((peaks - cum) / np.maximum(peaks, 1e-12)))
    return {
        "sharpe": float(sharpe),
        "total_return": float(cum[-1] - 1.0),
        "max_drawdown": max_dd,
        "avg_turnover": float(np.mean(turnovers)),
        "dsr": deflated_sharpe(arr, n_trials=n_trials),
        "killed": killed,
        "kill_reason": kill_reason,
        "risk_violations": violations,
    }
