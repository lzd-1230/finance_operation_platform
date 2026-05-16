"""PortfolioReward - simple portfolio reward aligned with single-stock baseline.

Training reward:
    absolute_return + alpha_return_vs_equal_weight_BH
    - transaction_cost_penalty - drawdown_increment_penalty

Other values may be logged for diagnostics, but rolling excess, terminal Sharpe,
terminal alpha, downside rolling risk, concentration, uncertainty, and dense
turnover penalties are intentionally not part of the reward.
"""

import os
import sys
from typing import Dict, List, Tuple
import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core.config import PortfolioConfig
from core.risk_metrics import RiskMetrics


class PortfolioReward:
    """
    组合级别奖励函数

    复用风险指标共享层
    """

    def __init__(self, config: PortfolioConfig):
        """
        初始化组合奖励函数

        Args:
            config: PortfolioConfig 实例
        """
        self.config = config
        self.risk_metrics = RiskMetrics()

        # Weights aligned with the single-stock baseline reward.
        self.w1 = config.weight_return
        self.w3 = config.weight_differential
        self.return_scale = float(getattr(config, 'reward_return_scale', 6.0))
        self.alpha_scale = float(getattr(config, 'reward_alpha_scale', 6.0))
        self.transaction_multiplier = float(getattr(config, 'reward_transaction_multiplier', 3.0))
        self.transaction_cap = float(getattr(config, 'reward_transaction_cap', 1.0))
        self.drawdown_penalty_scale = float(getattr(config, 'reward_drawdown_penalty_scale', 5.0))
        self.drawdown_weight = float(getattr(config, 'reward_drawdown_weight', 0.4))

        # History for metrics
        self.portfolio_returns_history: List[float] = []
        self.market_returns_history: List[float] = []
        self.benchmark_returns_history: List[float] = []
        self.portfolio_values_history: List[float] = []
        self.episode_peak_value: float = 0.0
        self.max_drawdown_pct: float = 0.0

    def calculate(
        self,
        portfolio_return: float,
        benchmark_return: float,
        total_value: float,
        initial_value: float,
        terminated: bool = False,
        transaction_cost: float = 0.0,
        exposure_uncertainty: float = 0.0,
        weights: np.ndarray = None,
        turnover: float = 0.0,
    ) -> Tuple[float, Dict, np.ndarray]:
        """
        计算组合奖励

        Args:
            portfolio_return: 组合收益率
            benchmark_return: 基准收益率
            total_value: 当前总资产
            initial_value: 初始资产
            transaction_cost: 当前 step 的真实交易成本金额
            terminated: 是否 episode 结束
            exposure_uncertainty/weights/turnover: 保留兼容输入，不参与 reward

        Returns:
            Tuple of (reward, reward_components, reward_vector)
        """
        portfolio_return = float(portfolio_return or 0.0)
        benchmark_return = float(benchmark_return or 0.0)
        total_value = float(total_value or 0.0)
        initial_value = float(initial_value or 0.0)

        # 1. Absolute close-to-close portfolio return, tanh-compressed.
        if portfolio_return > -0.999999:
            log_return_pct = np.log1p(portfolio_return) * 100.0
        else:
            log_return_pct = -100.0
        normalized_return = self.return_scale * np.tanh(log_return_pct / self.return_scale)
        absolute_return = self.w1 * normalized_return

        # 2. Single-step alpha vs equal-weight Buy & Hold, tanh-compressed.
        excess_return = portfolio_return - benchmark_return
        excess_pct = excess_return * 100.0
        normalized_alpha = self.alpha_scale * np.tanh(excess_pct / self.alpha_scale)
        alpha_return = self.w3 * normalized_alpha

        # 3. Transaction cost penalty: real execution cost only.
        transaction_cost = max(0.0, float(transaction_cost or 0.0))
        denominator = max(initial_value, total_value, 1e-8)
        transaction_pct = transaction_cost / denominator * 100.0
        transaction_penalty = min(
            self.transaction_cap,
            transaction_pct * self.transaction_multiplier,
        )

        # 4. Drawdown increment penalty: penalize only newly expanded max drawdown.
        if not self.portfolio_values_history:
            self.episode_peak_value = max(initial_value, total_value, 1e-8)
            self.max_drawdown_pct = 0.0
        self.episode_peak_value = max(self.episode_peak_value, total_value, 1e-8)
        current_drawdown_pct = (
            max(0.0, (self.episode_peak_value - total_value) / self.episode_peak_value * 100.0)
            if self.episode_peak_value > 0 else 0.0
        )
        drawdown_increase_pct = max(0.0, current_drawdown_pct - self.max_drawdown_pct)
        self.max_drawdown_pct = max(self.max_drawdown_pct, current_drawdown_pct)
        raw_drawdown_penalty = self.drawdown_penalty_scale * np.tanh(
            drawdown_increase_pct / max(self.drawdown_penalty_scale, 1e-8)
        )
        drawdown_penalty = self.drawdown_weight * raw_drawdown_penalty

        reward = (
            absolute_return
            + alpha_return
            - transaction_penalty
            - drawdown_penalty
        )

        self.portfolio_returns_history.append(portfolio_return)
        self.benchmark_returns_history.append(benchmark_return)
        self.portfolio_values_history.append(float(total_value))

        reward_components = {
            'absolute_return': float(absolute_return),
            'alpha_return': float(alpha_return),
            'transaction_penalty': float(-transaction_penalty),
            'drawdown_penalty': float(-drawdown_penalty),
            'raw_portfolio_return': portfolio_return,
            'raw_benchmark_return': benchmark_return,
            'excess_return': excess_return,
            'transaction_cost': transaction_cost,
            'transaction_pct': float(transaction_pct),
            'drawdown_pct': float(current_drawdown_pct),
            'drawdown_increase_pct': float(drawdown_increase_pct),
        }

        # Compatibility field only. It is no longer a 5-head MHV training target.
        reward_vector = np.array([float(reward)], dtype=np.float32)

        return reward, reward_components, reward_vector

    def reset(self) -> None:
        """重置历史记录"""
        self.portfolio_returns_history = []
        self.market_returns_history = []
        self.benchmark_returns_history = []
        self.portfolio_values_history = []
        self.episode_peak_value = 0.0
        self.max_drawdown_pct = 0.0

    def get_metrics(self) -> Dict:
        """
        获取奖励计算相关的指标

        Returns:
            指标字典
        """
        if len(self.portfolio_returns_history) < 2:
            return {
                'volatility': 0.0,
                'sharpe_ratio': 0.0,
                'max_drawdown': 0.0,
            }

        returns = np.array(self.portfolio_returns_history)

        return {
            'volatility': np.std(returns) * np.sqrt(252),  # Annualized
            'sharpe_ratio': self.risk_metrics.calculate_sharpe_ratio(returns),
            'max_drawdown': self.risk_metrics.calculate_max_drawdown(
                np.cumprod(1 + returns)
            ),
        }
