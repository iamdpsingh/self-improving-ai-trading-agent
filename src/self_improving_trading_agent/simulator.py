"""Realistic paper-trading simulator with independent RiskLimits, costs, stress, and DSR."""

import math

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import kurtosis, norm, skew


class RiskLimits(BaseModel):
    """Independent deterministic risk boundaries enforced outside adaptive policies."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    max_leverage: float = Field(default=1.0, gt=0.0, le=5.0)
    max_drawdown: float = Field(default=0.20, gt=0.01, le=0.95)
    max_daily_turnover: float = Field(default=2.0, gt=0.0, le=10.0)
    cost_bps: float = Field(default=2.0, ge=0.0, le=100.0)
    impact_bps: float = Field(default=1.0, ge=0.0, le=100.0)
    spread_bps: float = Field(default=0.0, ge=0.0, le=100.0)
    borrow_bps_annual: float = Field(default=0.0, ge=0.0, le=1000.0)
    latency_bars: int = Field(default=0, ge=0, le=10)
    max_volume_participation: float = Field(default=1.0, gt=0.0, le=1.0)
    use_l2_microstructure: bool = Field(default=False)


def build_synthetic_l2_book(
    mid_price: float,
    bar_volume: float,
    spread_bps: float = 2.0,
    levels: int = 5,
) -> dict:
    """Build a synthetic bar-derived L2 order book from OHLCV mid_price and bar_volume.

    IMPORTANT: This models simulated L2 depth derived purely from bar-level OHLCV/volume
    for research microstructure sensitivity testing — it is NOT a live exchange L2/L3 feed.
    """
    if (
        not math.isfinite(mid_price)
        or mid_price <= 0.0
        or not math.isfinite(bar_volume)
        or bar_volume < 0.0
        or not math.isfinite(spread_bps)
        or spread_bps < 0.0
        or isinstance(levels, bool)
        or not isinstance(levels, int)
        or not 1 <= levels <= 50
    ):
        raise ValueError("Invalid parameters for synthetic L2 order book")

    half_spread = (spread_bps * 0.5) * 1e-4
    step_frac = max(spread_bps * 0.5, 1.0) * 1e-4
    side_depth = float(bar_volume) * 0.15
    raw_weights = [1.0 + 0.5 * idx for idx in range(levels)]
    w_sum = sum(raw_weights)

    bids: list[dict[str, float]] = []
    asks: list[dict[str, float]] = []
    for idx in range(levels):
        sz = side_depth * (raw_weights[idx] / w_sum)
        bid_px = max(1e-6, float(mid_price) * (1.0 - half_spread - idx * step_frac))
        ask_px = float(mid_price) * (1.0 + half_spread + idx * step_frac)
        bids.append({"price": bid_px, "size": float(sz)})
        asks.append({"price": ask_px, "size": float(sz)})

    return {
        "mid_price": float(mid_price),
        "spread_bps": float(spread_bps),
        "bids": bids,
        "asks": asks,
    }


def simulate_l2_execution(
    order_fraction: float,
    book: dict,
    *,
    reference_notional: float = 100_000.0,
) -> dict:
    """Walk synthetic L2 book levels to compute VWAP execution, slippage_bps, and fill fraction.

    Operates on simulated bar-derived L2 books (or compatible {'bids', 'asks'} dicts),
    never live exchange order routing.
    """
    if (
        not math.isfinite(order_fraction)
        or not math.isfinite(reference_notional)
        or reference_notional <= 0.0
        or not isinstance(book, dict)
        or "bids" not in book
        or "asks" not in book
    ):
        raise ValueError("Invalid inputs for synthetic L2 execution")

    bids = book["bids"]
    asks = book["asks"]
    if not isinstance(bids, list) or not isinstance(asks, list) or not bids or not asks:
        raise ValueError("Book must contain non-empty 'bids' and 'asks' lists")

    bids_sorted = sorted(bids, key=lambda lv: float(lv["price"]), reverse=True)
    asks_sorted = sorted(asks, key=lambda lv: float(lv["price"]))

    raw_mid = book.get("mid_price")
    if raw_mid is not None:
        mid_price = float(raw_mid)
    else:
        mid_price = 0.5 * (float(bids_sorted[0]["price"]) + float(asks_sorted[0]["price"]))
    if not math.isfinite(mid_price) or mid_price <= 0.0:
        raise ValueError("Invalid book mid_price")

    if abs(order_fraction) <= 1e-12:
        return {
            "vwap_price": mid_price,
            "slippage_bps": 0.0,
            "filled_fraction": 1.0,
            "levels_consumed": 0,
        }

    is_buy = order_fraction > 0.0
    side_levels = asks_sorted if is_buy else bids_sorted
    target_notional = abs(float(order_fraction)) * float(reference_notional)
    target_shares = target_notional / mid_price

    remaining = target_shares
    filled_shares = 0.0
    notional_filled = 0.0
    levels_consumed = 0

    for lvl in side_levels:
        px = float(lvl["price"])
        sz = float(lvl["size"])
        if not math.isfinite(px) or not math.isfinite(sz) or px <= 0.0 or sz <= 0.0:
            continue
        take = min(remaining, sz)
        if take > 0.0:
            levels_consumed += 1
            filled_shares += take
            notional_filled += take * px
            remaining -= take
        if remaining <= 1e-12:
            break

    if filled_shares <= 1e-12:
        return {
            "vwap_price": mid_price,
            "slippage_bps": 0.0,
            "filled_fraction": 0.0,
            "levels_consumed": 0,
        }

    vwap_price = notional_filled / filled_shares
    filled_fraction = min(1.0, filled_shares / target_shares)
    side_sign = 1.0 if is_buy else -1.0
    slippage_bps = max(0.0, side_sign * ((vwap_price - mid_price) / mid_price) * 10_000.0)
    return {
        "vwap_price": float(vwap_price),
        "slippage_bps": float(slippage_bps),
        "filled_fraction": float(filled_fraction),
        "levels_consumed": int(levels_consumed),
    }


def _bootstrap_sharpe_ci(
    returns: np.ndarray, *, n_boot: int = 200, block_size: int = 5, seed: int = 42
) -> dict[str, float]:
    """Compute moving-block bootstrap 95% confidence interval for annualized Sharpe ratio."""
    arr = np.asarray(returns, dtype=float)
    n = len(arr)
    if n < 10:
        return {"mean": 0.0, "low": 0.0, "high": 0.0, "std": 0.0}
    rng = np.random.default_rng(seed)
    blk = max(1, min(int(block_size), n))
    n_blocks = math.ceil(n / blk)
    max_start = max(1, n - blk + 1)
    sharpes = np.empty(n_boot, dtype=float)
    for b_idx in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        sample = np.concatenate([arr[s : s + blk] for s in starts])[:n]
        std = float(np.std(sample, ddof=1))
        sharpes[b_idx] = (float(np.mean(sample)) / std) * math.sqrt(252.0) if std > 1e-12 else 0.0
    return {
        "mean": float(np.mean(sharpes)),
        "low": float(np.percentile(sharpes, 2.5)),
        "high": float(np.percentile(sharpes, 97.5)),
        "std": float(np.std(sharpes, ddof=1)) if n_boot > 1 else 0.0,
    }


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
    volumes: np.ndarray | None = None,
    latency_override: int | None = None,
    stress_impact_mult: float = 1.0,
    return_curve: bool = False,
) -> dict:
    """Simulate positions through independent RiskLimits with latency, fill limits, costs, and kill switch."""
    sig = np.asarray(raw_signals, dtype=float)
    ret = np.asarray(forward_returns, dtype=float) * stress_vol_mult
    if len(sig) != len(ret) or len(sig) < 10:
        raise ValueError("Aligned signal and return vectors (>= 10) required")

    vol_arr: np.ndarray | None = None
    med_vol = 1.0
    if volumes is not None:
        vol_arr = np.asarray(volumes, dtype=float)
        if len(vol_arr) != len(sig):
            raise ValueError("Aligned volume vector required")

    lag = limits.latency_bars if latency_override is None else max(0, int(latency_override))
    if lag > 0:
        eff_sig = np.zeros_like(sig)
        if lag < len(sig):
            eff_sig[lag:] = sig[:-lag]
    else:
        eff_sig = sig

    equity = 1.0
    peak = 1.0
    prev_pos = 0.0
    killed = False
    kill_reason = None
    violations = 0
    net_rets: list[float] = []
    turnovers: list[float] = []
    cost_drags: list[float] = []
    fill_ratios: list[float] = []
    l2_slippages_bps: list[float] = []

    for idx, (s_val, r_val) in enumerate(zip(eff_sig, ret, strict=True)):
        # Only already observed bars, including this decision bar, calibrate liquidity.
        if vol_arr is not None:
            history = vol_arr[max(0, idx - 63) : idx + 1]
            positive = history[history > 0]
            med_vol = float(np.median(positive)) if len(positive) else 1.0
        desired_delta = 0.0
        if killed:
            target = 0.0
        else:
            if not math.isfinite(s_val):
                violations += 1
                desired = 0.0
            else:
                clipped = float(np.clip(s_val, -limits.max_leverage, limits.max_leverage))
                if abs(clipped - s_val) > 1e-9:
                    violations += 1
                delta = clipped - prev_pos
                if abs(delta) > limits.max_daily_turnover:
                    clipped = prev_pos + math.copysign(limits.max_daily_turnover, delta)
                    violations += 1
                desired = clipped

            desired_delta = desired - prev_pos
            if limits.max_volume_participation < 1.0 or (
                vol_arr is not None and vol_arr[idx] <= 0.0
            ):
                rel_liq = max(0.0, float(vol_arr[idx]) / med_vol) if vol_arr is not None else 1.0
                max_part_delta = (
                    limits.max_daily_turnover * limits.max_volume_participation * rel_liq
                )
                if abs(desired_delta) > max_part_delta:
                    target = prev_pos + math.copysign(max_part_delta, desired_delta)
                else:
                    target = desired
            else:
                target = desired

        l2_slippage_cost = 0.0
        if limits.use_l2_microstructure and abs(target - prev_pos) > 1e-12:
            bar_vol = float(vol_arr[idx]) if vol_arr is not None else 10_000.0
            book_spread = (limits.spread_bps if limits.spread_bps > 0.0 else 2.0) * stress_cost_mult
            book = build_synthetic_l2_book(100.0, max(0.0, bar_vol), spread_bps=book_spread)
            exec_res = simulate_l2_execution(target - prev_pos, book, reference_notional=100_000.0)
            target = prev_pos + (target - prev_pos) * exec_res["filled_fraction"]
            l2_slip_bps = exec_res["slippage_bps"] * stress_impact_mult
            l2_slippage_cost = abs(target - prev_pos) * (l2_slip_bps * 1e-4)
            l2_slippages_bps.append(float(l2_slip_bps))

        turnover = abs(target - prev_pos)
        if not killed and abs(desired_delta) > 1e-12:
            fill_ratios.append(min(1.0, turnover / abs(desired_delta)))
        tx_cost = turnover * ((limits.cost_bps * stress_cost_mult) * 1e-4)
        impact_cost = (turnover**1.5) * (
            (limits.impact_bps * stress_cost_mult * stress_impact_mult) * 1e-4
        )
        spread_cost = turnover * ((0.5 * limits.spread_bps * stress_cost_mult) * 1e-4)
        borrow_cost = abs(min(0.0, target)) * ((limits.borrow_bps_annual / 252.0) * 1e-4)
        tx = tx_cost + impact_cost + spread_cost + borrow_cost + l2_slippage_cost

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
        cost_drags.append(tx)
        prev_pos = target

    arr = np.asarray(net_rets, dtype=float)
    mean_r = float(np.mean(arr))
    std_r = float(np.std(arr, ddof=1))
    sharpe = (mean_r / std_r) * math.sqrt(252.0) if std_r > 1e-12 else 0.0
    downside = np.minimum(arr, 0.0)
    downside_std = float(np.sqrt(np.mean(downside**2)))
    sortino = (
        (mean_r / downside_std) * math.sqrt(252.0)
        if downside_std > 1e-12
        else (float(sharpe) if mean_r > 0.0 else 0.0)
    )
    cum = np.cumprod(1.0 + arr)
    peaks = np.maximum.accumulate(cum)
    max_dd = float(np.max((peaks - cum) / np.maximum(peaks, 1e-12)))
    ann_ret = float(cum[-1] ** (252.0 / len(arr)) - 1.0) if cum[-1] > 0.0 else -1.0
    calmar = ann_ret / max_dd if max_dd > 1e-12 else 0.0

    result = {
        "sharpe": float(sharpe),
        "total_return": float(cum[-1] - 1.0),
        "max_drawdown": max_dd,
        "avg_turnover": float(np.mean(turnovers)),
        "dsr": deflated_sharpe(arr, n_trials=n_trials),
        "killed": killed,
        "kill_reason": kill_reason,
        "risk_violations": violations,
        "total_cost_drag": float(sum(cost_drags)),
        "fill_rate": float(np.mean(fill_ratios)) if fill_ratios else 1.0,
        "sortino_ratio": float(sortino),
        "calmar_ratio": float(calmar),
        "sharpe_ci": _bootstrap_sharpe_ci(arr),
        "avg_l2_slippage_bps": float(np.mean(l2_slippages_bps)) if l2_slippages_bps else 0.0,
    }
    if return_curve:
        result["equity_curve"] = cum.tolist()
        result["net_returns"] = arr.tolist()
    return result


def run_stress_battery(
    raw_signals: np.ndarray,
    forward_returns: np.ndarray,
    limits: RiskLimits,
    *,
    n_trials: int = 1,
    volumes: np.ndarray | None = None,
) -> dict:
    """Evaluate a signal sequence across cost/volatility, latency, liquidity, and misspecification shocks."""
    sig = np.asarray(raw_signals, dtype=float)
    rng = np.random.default_rng(7)
    sig_std = max(float(np.std(sig)), 0.05) if len(sig) > 0 else 0.05
    perturbed = np.clip(
        sig + rng.normal(0.0, 0.20 * sig_std, size=len(sig)),
        -limits.max_leverage,
        limits.max_leverage,
    )
    liq_limits = limits.model_copy(
        update={"max_volume_participation": min(limits.max_volume_participation, 0.25)}
    )

    scenarios = {
        "cost_vol_stress": evaluate_strategy(
            sig,
            forward_returns,
            limits,
            n_trials=n_trials,
            stress_cost_mult=2.5,
            stress_vol_mult=1.5,
            volumes=volumes,
        ),
        "latency_shock": evaluate_strategy(
            sig,
            forward_returns,
            limits,
            n_trials=n_trials,
            volumes=volumes,
            latency_override=limits.latency_bars + 1,
        ),
        "liquidity_shock": evaluate_strategy(
            sig,
            forward_returns,
            liq_limits,
            n_trials=n_trials,
            volumes=volumes,
            stress_impact_mult=3.0,
        ),
        "signal_misspecification": evaluate_strategy(
            perturbed,
            forward_returns,
            limits,
            n_trials=n_trials,
            volumes=volumes,
        ),
    }
    worst_drawdown = max(s["max_drawdown"] for s in scenarios.values())
    any_killed = any(s["killed"] for s in scenarios.values())
    all_passed = not any_killed and all(s["risk_violations"] == 0 for s in scenarios.values())
    return {
        "scenarios": scenarios,
        "worst_drawdown": float(worst_drawdown),
        "any_killed": bool(any_killed),
        "all_passed": bool(all_passed),
    }
