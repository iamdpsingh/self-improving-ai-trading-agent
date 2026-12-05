"""Causal point-in-time market bar ingestion, feature engineering, and chronological splitting."""

from datetime import UTC, datetime, timedelta

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .security import AgentError, sha256_hex


class MarketBar(BaseModel):
    """Single OHLCV bar with explicit event and availability timestamps."""

    model_config = ConfigDict(extra="forbid")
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


class CausalMarketDataset(BaseModel):
    """Validated chronological market dataset with train/validation/untouched-holdout splits."""

    model_config = ConfigDict(extra="forbid")
    symbol: str = Field(min_length=1, max_length=32)
    bars: list[MarketBar] = Field(min_length=90, max_length=20_000)
    train_ratio: float = Field(default=0.55, gt=0.2, lt=0.8)
    val_ratio: float = Field(default=0.25, gt=0.1, lt=0.5)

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
        # Align features at t predicting forward return r_{t+1} (length = len(bars) - 1)
        n = len(rets)
        feats = np.zeros((n, 6), dtype=float)
        for t in range(n):
            r_hist = rets[: t + 1]
            v_hist = vols[1 : t + 2]
            ret1 = r_hist[-1]
            mom5 = float(np.mean(r_hist[-5:])) if len(r_hist) >= 5 else ret1
            mom20 = float(np.mean(r_hist[-20:])) if len(r_hist) >= 20 else mom5
            vol10 = float(np.std(r_hist[-10:], ddof=1)) if len(r_hist) >= 10 else 0.01
            vol20 = float(np.std(r_hist[-20:], ddof=1)) if len(r_hist) >= 20 else vol10
            vol_ratio = float(v_hist[-1] / max(float(np.mean(v_hist[-10:])), 1.0))
            feats[t] = [ret1, mom5, mom20, vol10, vol20, vol_ratio]

        # Skip initial 20 warmup bars; predict forward 1-step return rets[t+1] from feats[t]
        start = 20
        x_all = feats[start:-1]
        y_all = rets[start + 1 :]
        ts_all = [b.timestamp for b in self.bars[start + 1 : -1]]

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
            "feature_names": ["ret1", "mom5", "mom20", "vol10", "vol20", "vol_ratio"],
            "x_train": x_all[:tr_end],
            "y_train": y_all[:tr_end],
            "x_val": x_all[tr_end:va_end],
            "y_val": y_all[tr_end:va_end],
            "x_holdout": x_all[va_end:],
            "y_holdout": y_all[va_end:],
            "dataset_sha256": sha256_hex([b.model_dump() for b in self.bars]),
            "holdout_sha256": sha256_hex(holdout_payload),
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
