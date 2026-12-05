"""Standalone Self-Improving AI Trading Agent (Component 81)."""

from .data import CausalMarketDataset, generate_regime_bars
from .loop import LoopConfig, TradingAgentEngine
from .security import AgentDatabase, AuthStore, verify_audit_chain
from .simulator import RiskLimits, evaluate_strategy

__all__ = [
    "AgentDatabase",
    "AuthStore",
    "CausalMarketDataset",
    "LoopConfig",
    "RiskLimits",
    "TradingAgentEngine",
    "evaluate_strategy",
    "generate_regime_bars",
    "verify_audit_chain",
]
