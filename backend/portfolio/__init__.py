"""
Portfolio Trading Module

Multi-stock portfolio trading environment and training.
"""

# Core modules (no external dependencies)
from .portfolio_state import PortfolioState
from .reward import PortfolioReward
from .networks import PortfolioActorCritic

# Optional modules (require data files or models)
# Use lazy import to avoid dependency issues during testing
def __getattr__(name):
    if name == 'PortfolioEnv':
        from .env_portfolio import PortfolioEnv
        return PortfolioEnv
    elif name == 'PortfolioStockScorer':
        from .stock_scorer import PortfolioStockScorer
        return PortfolioStockScorer
    elif name == 'PortfolioTrainer':
        from .train_portfolio import PortfolioTrainer
        return PortfolioTrainer
    elif name == 'PortfolioVisualizer':
        from .visualizer import PortfolioVisualizer
        return PortfolioVisualizer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    'PortfolioState',
    'PortfolioReward',
    'PortfolioActorCritic',
    # Available via lazy import:
    'PortfolioEnv',
    'PortfolioStockScorer',
    'PortfolioTrainer',
    'PortfolioVisualizer',
]
