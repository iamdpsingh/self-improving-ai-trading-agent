"""Standalone Self-Improving AI Trading Agent (Component 81)."""

from .cv import bootstrap_sharpe_ci, evaluate_purged_cv, purged_kfold_splits
from .dashboard import get_dashboard_html
from .data import CausalMarketDataset, align_pit_series, generate_regime_bars
from .ledger import LedgerPolicy, LedgerRequest, reconcile_ledger
from .loop import LoopConfig, TradingAgentEngine
from .paper import PaperTradingManager
from .security import (
    AgentDatabase,
    AgentError,
    AuthStore,
    StorageBackend,
    safe_resolve_data_path,
    sanitize_identifier,
    sanitize_text,
    verify_audit_chain,
)
from .simulator import RiskLimits, evaluate_strategy

try:
    from .cv import combinatorial_purged_cv, rolling_walk_forward
except ImportError:  # pragma: no cover - optional before module merge
    combinatorial_purged_cv = None  # type: ignore[assignment]
    rolling_walk_forward = None  # type: ignore[assignment]

try:
    from .portfolio import (
        align_universe_bars,
        evaluate_portfolio,
        neutralize_weights,
        optimize_portfolio_weights,
        shrunk_covariance,
    )
except ImportError:  # pragma: no cover - optional before module merge
    align_universe_bars = None  # type: ignore[assignment]
    evaluate_portfolio = None  # type: ignore[assignment]
    neutralize_weights = None  # type: ignore[assignment]
    optimize_portfolio_weights = None  # type: ignore[assignment]
    shrunk_covariance = None  # type: ignore[assignment]

try:
    from .adapters import (
        CSVBarAdapter,
        HistoricalDataAdapter,
        JSONBarAdapter,
        SQLiteBarAdapter,
    )
except ImportError:  # pragma: no cover - optional before module merge
    CSVBarAdapter = None  # type: ignore[assignment,misc]
    HistoricalDataAdapter = None  # type: ignore[assignment,misc]
    JSONBarAdapter = None  # type: ignore[assignment,misc]
    SQLiteBarAdapter = None  # type: ignore[assignment,misc]

__version__ = "0.4.0"

__all__ = [
    "AgentDatabase",
    "AgentError",
    "AuthStore",
    "CSVBarAdapter",
    "CausalMarketDataset",
    "HistoricalDataAdapter",
    "JSONBarAdapter",
    "LoopConfig",
    "LedgerPolicy",
    "LedgerRequest",
    "reconcile_ledger",
    "PaperTradingManager",
    "RiskLimits",
    "SQLiteBarAdapter",
    "StorageBackend",
    "TradingAgentEngine",
    "__version__",
    "align_pit_series",
    "align_universe_bars",
    "bootstrap_sharpe_ci",
    "combinatorial_purged_cv",
    "evaluate_portfolio",
    "evaluate_purged_cv",
    "evaluate_strategy",
    "generate_regime_bars",
    "get_dashboard_html",
    "neutralize_weights",
    "optimize_portfolio_weights",
    "purged_kfold_splits",
    "rolling_walk_forward",
    "safe_resolve_data_path",
    "sanitize_identifier",
    "sanitize_text",
    "shrunk_covariance",
    "verify_audit_chain",
]
