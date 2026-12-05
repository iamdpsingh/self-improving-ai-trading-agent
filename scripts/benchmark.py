"""Frozen multi-regime benchmark and latency measurement for Project 81."""

import tempfile
import time

from self_improving_trading_agent.data import generate_regime_bars
from self_improving_trading_agent.loop import TradingAgentEngine
from self_improving_trading_agent.security import AgentDatabase


def main():
    with tempfile.TemporaryDirectory() as tmp:
        eng = TradingAgentEngine(AgentDatabase(tmp))
        t0 = time.monotonic()
        mom = eng.run_improvement_loop(
            {
                "symbol": "MOM",
                "bars": generate_regime_bars(count=260, seed=7, regime="predictable_momentum"),
            },
            {"experiment_id": "bench-mom", "min_sharpe_improvement": 0.05, "min_dsr": 0.50},
        )
        mr = eng.run_improvement_loop(
            {
                "symbol": "MR",
                "bars": generate_regime_bars(count=260, seed=21, regime="mean_reverting"),
            },
            {"experiment_id": "bench-mr", "min_sharpe_improvement": 0.05, "min_dsr": 0.50},
        )
        crisis = eng.run_improvement_loop(
            {
                "symbol": "CRISIS",
                "bars": generate_regime_bars(count=260, seed=13, regime="crisis_shift"),
            },
            {"experiment_id": "bench-crisis", "min_sharpe_improvement": 0.30, "min_dsr": 0.85},
        )
        elapsed = time.monotonic() - t0
        assert mom["promoted"] is True
        assert mr["promoted"] is True
        assert len(crisis["trials"]) == 3
        assert elapsed < 30.0
    print(
        f"PASS: Project 81 frozen 3-regime benchmark completed in {elapsed:.2f}s "
        f"(mom={mom['selected_model']}, mr={mr['selected_model']}, crisis_promoted={crisis['promoted']})"
    )


if __name__ == "__main__":
    main()
