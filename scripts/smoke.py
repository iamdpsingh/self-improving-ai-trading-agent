"""End-to-end smoke & frozen multi-regime evaluation check for Project 81."""

import tempfile

from self_improving_trading_agent.data import generate_regime_bars
from self_improving_trading_agent.loop import TradingAgentEngine
from self_improving_trading_agent.security import AgentDatabase, AuthStore, verify_audit_chain


def main():
    with tempfile.TemporaryDirectory() as tmp:
        db = AgentDatabase(tmp)
        AuthStore(tmp).initialize()
        eng = TradingAgentEngine(db)

        # 1. Predictable momentum regime -> adaptive candidate outperforms and promotes
        res1 = eng.run_improvement_loop(
            {
                "symbol": "MOM",
                "bars": generate_regime_bars(count=260, seed=7, regime="predictable_momentum"),
            },
            {"experiment_id": "exp-mom", "min_sharpe_improvement": 0.05, "min_dsr": 0.50},
        )
        assert res1["promoted"] is True

        # 2. Pure random walk -> candidates rejected honestly
        res2 = eng.run_improvement_loop(
            {
                "symbol": "RND",
                "bars": generate_regime_bars(count=260, seed=99, regime="random_walk"),
            },
            {"experiment_id": "exp-rnd", "min_sharpe_improvement": 0.5, "min_dsr": 0.90},
        )
        assert res2["promoted"] is False
        assert verify_audit_chain(db)["valid"] is True
    print("PASS: Project 81 end-to-end improvement loop, honest rejection, and audit verification")


if __name__ == "__main__":
    main()
