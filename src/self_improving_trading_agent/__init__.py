"""Standalone Self-Improving AI Trading Agent (Component 81)."""

from .dashboard import get_dashboard_html
from .data import CausalMarketDataset, generate_regime_bars
from .loop import LoopConfig, TradingAgentEngine
from .paper import PaperTradingManager
from .security import (
    AgentDatabase,
    AgentError,
    AuthStore,
    sanitize_identifier,
    sanitize_text,
    verify_audit_chain,
)
from .simulator import RiskLimits, evaluate_strategy

__version__ = "0.3.0"

__all__ = [
    "AgentDatabase",
    "AgentError",
    "AuthStore",
    "CausalMarketDataset",
    "LoopConfig",
    "PaperTradingManager",
    "RiskLimits",
    "TradingAgentEngine",
    "__version__",
    "evaluate_strategy",
    "generate_regime_bars",
    "get_dashboard_html",
    "sanitize_identifier",
    "sanitize_text",
    "verify_audit_chain",
]
