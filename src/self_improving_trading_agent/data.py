"""Causal point-in-time market bar ingestion, feature engineering, and chronological splitting."""

import math
from bisect import bisect_left
from datetime import UTC, datetime, timedelta
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .security import AgentError, sha256_hex

FEATURE_NAMES_V1 = ["ret1", "mom5", "mom20", "vol10", "vol20", "vol_ratio"]
FEATURE_NAMES_V2 = [
    *FEATURE_NAMES_V1,
    "parkinson_vol",
    "gk_vol",
    "rsi14",
    "zscore20",
    "vol_of_vol",
    "drawdown20",
    "autocorr1",
    "atr_ratio",
]


class MarketBar(BaseModel):
    """Single OHLCV bar with explicit event and availability timestamps."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    timestamp: str = Field(min_length=10, max_length=64)
    available_at: str = Field(min_length=10, max_length=64)
    open: float = Field(gt=0.0)
    high: float = Field(gt=0.0)
    low: float = Field(gt=0.0)
    close: float = Field(gt=0.0)
    volume: float = Field(ge=0.0)

    @field_validator("timestamp", "available_at")
    @classmethod
    def validate_instant(cls, value: str) -> str:
        instant = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if instant.tzinfo is None or instant.utcoffset() is None:
            raise ValueError("Timezone-aware timestamp required")
        return instant.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")

    @model_validator(mode="after")
    def validate_bar(self):
        if self.available_at < self.timestamp:
            raise AgentError("Bar available_at cannot precede observation timestamp")
        if self.low > min(self.open, self.close) or self.high < max(self.open, self.close):
            raise AgentError("Invalid OHLC bounds")
        return self


def compute_feature_matrix(bars: list, *, feature_version: str = "v1") -> np.ndarray:
    """Compute strictly causal trailing feature vectors for bars[1:] (one row per return)."""
    if len(bars) < 2:
        n_features = len(FEATURE_NAMES_V2) if feature_version == "v2" else len(FEATURE_NAMES_V1)
        return np.zeros((0, n_features), dtype=float)

    def _get(bar, key: str) -> float:
        return float(getattr(bar, key) if hasattr(bar, key) else bar[key])

    closes = np.array([_get(b, "close") for b in bars], dtype=float)
    vols = np.array([_get(b, "volume") for b in bars], dtype=float)
    rets = np.diff(closes) / closes[:-1]
    n = len(rets)
    is_v2 = feature_version == "v2"
    n_features = len(FEATURE_NAMES_V2) if is_v2 else len(FEATURE_NAMES_V1)
    feats = np.zeros((n, n_features), dtype=float)

    if is_v2:
        opens = np.array([_get(b, "open") for b in bars], dtype=float)
        highs = np.array([_get(b, "high") for b in bars], dtype=float)
        lows = np.array([_get(b, "low") for b in bars], dtype=float)
        tr = np.empty(len(bars), dtype=float)
        tr[0] = highs[0] - lows[0]
        tr[1:] = np.maximum(
            highs[1:] - lows[1:],
            np.maximum(np.abs(highs[1:] - closes[:-1]), np.abs(lows[1:] - closes[:-1])),
        )
        vol5 = np.array(
            [
                float(np.std(rets[max(0, t - 4) : t + 1], ddof=1)) if t >= 4 else 0.01
                for t in range(n)
            ],
            dtype=float,
        )

    for t in range(n):
        r_hist = rets[: t + 1]
        v_hist = vols[1 : t + 2]
        ret1 = r_hist[-1]
        mom5 = float(np.mean(r_hist[-5:])) if len(r_hist) >= 5 else ret1
        mom20 = float(np.mean(r_hist[-20:])) if len(r_hist) >= 20 else mom5
        vol10 = float(np.std(r_hist[-10:], ddof=1)) if len(r_hist) >= 10 else 0.01
        vol20 = float(np.std(r_hist[-20:], ddof=1)) if len(r_hist) >= 20 else vol10
        vol_ratio = float(v_hist[-1] / max(float(np.mean(v_hist[-10:])), 1.0))
        if not is_v2:
            feats[t] = [ret1, mom5, mom20, vol10, vol20, vol_ratio]
            continue

        end_bar = t + 2
        w10_start = max(0, end_bar - 10)
        w14_start = max(0, end_bar - 14)
        w20_start = max(0, end_bar - 20)

        log_hl = np.log(highs[w10_start:end_bar] / lows[w10_start:end_bar])
        log_co = np.log(closes[w10_start:end_bar] / opens[w10_start:end_bar])
        parkinson_vol = float(np.sqrt(float(np.mean(log_hl**2)) / (4.0 * math.log(2.0))))
        gk_var = float(np.mean(0.5 * (log_hl**2) - (2.0 * math.log(2.0) - 1.0) * (log_co**2)))
        gk_vol = float(np.sqrt(max(0.0, gk_var)))

        r14 = r_hist[-14:]
        avg_gain = float(np.mean(np.maximum(r14, 0.0)))
        avg_loss = float(np.mean(np.maximum(-r14, 0.0)))
        rsi14 = float(avg_gain / (avg_gain + avg_loss)) if (avg_gain + avg_loss) > 1e-12 else 0.5

        c20 = closes[w20_start:end_bar]
        c20_std = float(np.std(c20, ddof=1)) if len(c20) >= 2 else 0.0
        zscore20 = float((c20[-1] - float(np.mean(c20))) / c20_std) if c20_std > 1e-12 else 0.0
        vol_of_vol = float(np.std(vol5[max(0, t - 14) : t + 1], ddof=1)) if t >= 5 else 0.0
        peak20 = float(np.max(c20))
        drawdown20 = float((peak20 - c20[-1]) / max(peak20, 1e-12))

        r20 = r_hist[-20:]
        if len(r20) >= 5:
            r0, r1 = r20[:-1], r20[1:]
            s0, s1 = float(np.std(r0)), float(np.std(r1))
            autocorr1 = (
                float(np.mean((r0 - np.mean(r0)) * (r1 - np.mean(r1))) / (s0 * s1))
                if (s0 > 1e-12 and s1 > 1e-12)
                else 0.0
            )
        else:
            autocorr1 = 0.0

        atr14 = float(np.mean(tr[w14_start:end_bar]))
        atr_ratio = float(atr14 / max(float(closes[t + 1]), 1e-12))
        feats[t] = [
            ret1,
            mom5,
            mom20,
            vol10,
            vol20,
            vol_ratio,
            parkinson_vol,
            gk_vol,
            rsi14,
            zscore20,
            vol_of_vol,
            drawdown20,
            autocorr1,
            atr_ratio,
        ]
    return feats


class CausalMarketDataset(BaseModel):
    """Validated chronological market dataset with train/validation/untouched-holdout splits."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    symbol: str = Field(min_length=1, max_length=32)
    bars: list[MarketBar] = Field(min_length=90, max_length=20_000)
    train_ratio: float = Field(default=0.55, gt=0.2, lt=0.8)
    val_ratio: float = Field(default=0.25, gt=0.1, lt=0.5)
    feature_version: Literal["v1", "v2"] = "v1"

    @model_validator(mode="after")
    def validate_chronology(self):
        if self.train_ratio + self.val_ratio >= 0.95:
            raise AgentError("Untouched holdout split must retain at least 5% of bars")
        ts = [b.timestamp for b in self.bars]
        if ts != sorted(set(ts)):
            raise AgentError("Strictly increasing unique bar timestamps required")
        # Decisions occur at each bar's close timestamp. Late publications must
        # be aligned by an upstream PIT adapter, never silently used at that close.
        if any(b.available_at > b.timestamp for b in self.bars):
            raise AgentError("Bar unavailable at close decision time")
        return self

    def build_features_and_splits(self) -> dict:
        """Compute purely causal trailing features and chronological train/val/holdout arrays."""
        closes = np.array([b.close for b in self.bars], dtype=float)
        vols = np.array([b.volume for b in self.bars], dtype=float)
        rets = np.diff(closes) / closes[:-1]
        is_v2 = self.feature_version == "v2"
        feats = compute_feature_matrix(self.bars, feature_version=self.feature_version)

        # Skip initial 20 warmup bars; predict forward 1-step return rets[t+1] from feats[t]
        start = 20
        x_all = feats[start:-1]
        y_all = rets[start + 1 :]
        ts_all = [b.timestamp for b in self.bars[start + 1 : -1]]
        vols_all = vols[start + 1 : -1]

        m = len(y_all)
        tr_end = int(m * self.train_ratio)
        va_end = int(m * (self.train_ratio + self.val_ratio))
        holdout_payload = {
            "symbol": self.symbol,
            "timestamps": ts_all[va_end:],
            "y": y_all[va_end:].tolist(),
        }
        return {
            "symbol": self.symbol,
            "feature_version": self.feature_version,
            "feature_names": list(FEATURE_NAMES_V2 if is_v2 else FEATURE_NAMES_V1),
            "x_train": x_all[:tr_end],
            "y_train": y_all[:tr_end],
            "x_val": x_all[tr_end:va_end],
            "y_val": y_all[tr_end:va_end],
            "x_holdout": x_all[va_end:],
            "y_holdout": y_all[va_end:],
            "timestamps_val": ts_all[tr_end:va_end],
            "timestamps_holdout": ts_all[va_end:],
            "volumes_val": vols_all[tr_end:va_end],
            "volumes_holdout": vols_all[va_end:],
            "dataset_sha256": sha256_hex([b.model_dump() for b in self.bars]),
            "holdout_sha256": sha256_hex(holdout_payload),
        }


def align_pit_series(bars: list[dict]) -> dict:
    """Align late-published bars forward to the earliest valid decision clock (>= available_at)."""
    if not bars:
        return {"bars": [], "aligned_count": 0, "dropped_count": 0}
    try:
        validated = [MarketBar.model_validate(bar) for bar in bars]
    except ValidationError as exc:
        raise AgentError("Invalid market bar in PIT alignment") from exc

    decision_clocks = sorted({b.timestamp for b in validated})
    aligned_by_ts: dict[str, tuple[tuple[str, str], dict]] = {}
    aligned_count = 0
    dropped_count = 0

    for bar in validated:
        target_ts = bar.timestamp
        if bar.available_at > bar.timestamp:
            idx = bisect_left(decision_clocks, bar.available_at)
            if idx >= len(decision_clocks):
                dropped_count += 1
                continue
            target_ts = decision_clocks[idx]
            aligned_count += 1

        record = bar.model_dump()
        record["timestamp"] = target_ts
        priority = (bar.timestamp, bar.available_at)
        existing = aligned_by_ts.get(target_ts)
        if existing is None or priority > existing[0]:
            aligned_by_ts[target_ts] = (priority, record)

    aligned_bars = [aligned_by_ts[ts][1] for ts in sorted(aligned_by_ts)]
    return {
        "bars": aligned_bars,
        "aligned_count": aligned_count,
        "dropped_count": dropped_count,
    }


def generate_regime_bars(
    *,
    symbol: str = "SYNTH",
    count: int = 240,
    seed: int = 42,
    regime: str = "predictable_momentum",
) -> list[dict]:
    """Generate deterministic multi-regime OHLCV bars for reproducible testing and evaluation."""
    rng = np.random.default_rng(seed)
    price = 100.0
    bars = []
    prev_ret = 0.0
    garch_sigma = 0.008
    prev_shock = 0.0
    crash_idx = count // 2
    for i in range(count):
        if regime == "predictable_momentum":
            noise = float(rng.normal(0.0, 0.004))
            ret = 0.55 * prev_ret + 0.0008 + noise
        elif regime == "mean_reverting":
            noise = float(rng.normal(0.0, 0.006))
            ret = -0.45 * prev_ret + noise
        elif regime == "random_walk":
            ret = float(rng.normal(0.0, 0.012))
        elif regime == "crisis_shift":
            vol = 0.035 if i >= count // 2 else 0.006
            drift = -0.004 if i >= count // 2 else 0.001
            ret = drift + float(rng.normal(0.0, vol))
        elif regime == "volatility_clustering":
            garch_sigma = float(
                np.clip(
                    math.sqrt(0.000008 + 0.72 * (garch_sigma**2) + 0.22 * (prev_shock**2)),
                    0.003,
                    0.05,
                )
            )
            shock = float(rng.normal(0.0, garch_sigma))
            ret = 0.15 * prev_ret + shock
            prev_shock = shock
        elif regime == "flash_crash":
            if i == crash_idx:
                ret = -0.09 + float(rng.normal(0.0, 0.01))
            elif i == crash_idx + 1:
                ret = -0.06 + float(rng.normal(0.0, 0.012))
            elif i == crash_idx + 2:
                ret = 0.035 + float(rng.normal(0.0, 0.015))
            elif crash_idx + 3 <= i < crash_idx + 18:
                ret = float(rng.normal(0.0, 0.022))
            else:
                ret = 0.0005 + float(rng.normal(0.0, 0.005))
        else:
            raise AgentError(f"Unsupported synthetic regime '{regime}'")

        ret = float(np.clip(ret, -0.25, 0.25))
        open_p = price
        close_p = max(1.0, open_p * (1.0 + ret))
        high_p = max(open_p, close_p) * (1.0 + abs(float(rng.normal(0.0, 0.002))))
        low_p = min(open_p, close_p) * (1.0 - abs(float(rng.normal(0.0, 0.002))))
        ts = (
            (datetime(2025, 1, 1, 16, tzinfo=UTC) + timedelta(days=i))
            .isoformat()
            .replace("+00:00", "Z")
        )
        bars.append(
            {
                "timestamp": ts,
                "available_at": ts,
                "open": round(open_p, 6),
                "high": round(high_p, 6),
                "low": round(low_p, 6),
                "close": round(close_p, 6),
                "volume": float(10_000 + int(abs(ret) * 1_000_000)),
            }
        )
        price = close_p
        prev_ret = ret
    return bars


def inject_misspecification_noise(
    bars: list[dict], *, noise_std: float = 0.005, seed: int = 42
) -> list[dict]:
    """Perturb OHLC prices with bounded noise while preserving timestamps and valid OHLC bounds."""
    if not math.isfinite(noise_std) or noise_std < 0.0:
        raise AgentError("noise_std must be a finite non-negative float")
    rng = np.random.default_rng(seed)
    noisy_bars: list[dict] = []
    for raw in bars:
        try:
            bar = MarketBar.model_validate(raw)
        except ValidationError as exc:
            raise AgentError("Invalid market bar for noise injection") from exc
        open_n = max(1e-6, round(bar.open * (1.0 + float(rng.normal(0.0, noise_std))), 6))
        close_n = max(1e-6, round(bar.close * (1.0 + float(rng.normal(0.0, noise_std))), 6))
        upper_wick = max(0.0, bar.high - max(bar.open, bar.close)) * (
            1.0 + abs(float(rng.normal(0.0, noise_std)))
        )
        lower_wick = max(0.0, min(bar.open, bar.close) - bar.low) * (
            1.0 + abs(float(rng.normal(0.0, noise_std)))
        )
        high_n = round(max(open_n, close_n) + upper_wick, 6)
        low_n = max(1e-6, round(min(open_n, close_n) - lower_wick, 6))
        # Ensure rounding never breaks OHLC ordering invariants.
        high_n = max(high_n, open_n, close_n)
        low_n = min(low_n, open_n, close_n)
        noisy_bars.append(
            {
                "timestamp": raw["timestamp"],
                "available_at": raw["available_at"],
                "open": open_n,
                "high": high_n,
                "low": low_n,
                "close": close_n,
                "volume": bar.volume,
            }
        )
    return noisy_bars
