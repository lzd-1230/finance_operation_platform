"""
PortfolioReward - 组合级别奖励函数

R = w1 * R_portfolio - w2 * Downside + w3 * Differential

简化版本：移除换手率惩罚和集中度惩罚，与SingleStockDayEnv对齐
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

        # Weights (aligned with SingleStockDayEnv, no turnover/concentration penalties)
        self.w1 = config.weight_return
        self.w2 = config.weight_downside
        self.w3 = config.weight_differential

        # History for metrics
        self.portfolio_returns_history: List[float] = []
        self.market_returns_history: List[float] = []
        self.benchmark_returns_history: List[float] = []
        self.reward_window = 20

    def calculate(
        self,
        portfolio_return: float,
        benchmark_return: float,
        total_value: float,
        initial_value: float,
        terminated: bool = False,
        exposure_uncertainty: float = 0.0
    ) -> Tuple[float, Dict, np.ndarray]:
        """
        计算组合奖励（简化版本）

        移除：
        - 换手率惩罚（Agent应自主学习交易频率）
        - 集中度惩罚（Agent应根据市场情况决定持仓集中度）

        Args:
            portfolio_return: 组合收益率
            benchmark_return: 基准收益率
            total_value: 当前总资产
            initial_value: 初始资产
            exposure_uncertainty: 当前持仓不确定性暴露 (0~1)
            terminated: 是否 episode 结束

        Returns:
            Tuple of (reward, reward_components, reward_vector)
        """
        # 1. Portfolio Return (annualized approximation)
        # Daily return scaled to annual
        annualized_return = portfolio_return * 100  # Convert to percentage
        RETURN_SCALE = 10.0
        normalized_return = RETURN_SCALE * np.tanh(annualized_return / RETURN_SCALE)

        # 2. Downside Risk
        self.portfolio_returns_history.append(portfolio_return)
        self.benchmark_returns_history.append(benchmark_return)
        if len(self.portfolio_returns_history) > self.reward_window:
            self.portfolio_returns_history.pop(0)
            self.benchmark_returns_history.pop(0)

        downside_risk = self.risk_metrics.calculate_downside_risk(
            np.array(self.portfolio_returns_history),
            scale=2.0
        )

        # 3. Differential Return (vs benchmark)
        excess_return = portfolio_return - benchmark_return
        DIFF_SCALE = 5.0
        differential_return = DIFF_SCALE * np.tanh(excess_return * 100 / DIFF_SCALE)

        # 4. Drawdown penalty
        drawdown_penalty = 0.0
        if total_value < initial_value * 0.8:
            drawdown = (initial_value - total_value) / initial_value
            drawdown_penalty = drawdown * 10

        # 5. Uncertainty exposure penalty
        uncertainty_penalty = self.config.weight_uncertainty * max(
            0.0,
            float(exposure_uncertainty) - float(self.config.uncertainty_threshold),
        )

        # Calculate reward (simplified, aligned with SingleStockDayEnv)
        # Tolerance band for downside: small fluctuations shouldn't dominate reward
        effective_downside = max(0.0, downside_risk - 0.1)
        reward = (
            self.w1 * normalized_return -
            self.w2 * effective_downside +
            self.w3 * differential_return -
            drawdown_penalty -
            uncertainty_penalty
        )

        # Terminal reward
        terminal_reward = 0.0
        terminal_diff_reward = 0.0
        if terminated:
            total_return = (total_value - initial_value) / initial_value * 100
            terminal_reward = 30.0 * np.tanh(total_return / 30.0)
            reward += terminal_reward

            # Final excess return (vs cumulative benchmark)
            if len(self.benchmark_returns_history) > 0:
                cumulative_benchmark = (np.prod(1 + np.array(self.benchmark_returns_history)) - 1) * 100
            else:
                cumulative_benchmark = 0.0
            final_excess = total_return - cumulative_benchmark
            terminal_diff_reward = 15.0 * np.tanh(final_excess / 15.0)
            reward += terminal_diff_reward

        # Reward components for logging
        reward_components = {
            'annualized_return': self.w1 * normalized_return,
            'downside_penalty': -self.w2 * downside_risk,
            'differential_return': self.w3 * differential_return,
            'drawdown_penalty': -drawdown_penalty,
            'uncertainty_penalty': -uncertainty_penalty,
            'terminal_reward': terminal_reward,
            'terminal_diff_reward': terminal_diff_reward,
            'raw_portfolio_return': portfolio_return,
            'raw_benchmark_return': benchmark_return,
            'excess_return': excess_return,
            'uncertainty_exposure': float(exposure_uncertainty),
            'max_drawdown': self.risk_metrics.calculate_max_drawdown(
                np.cumprod(1 + np.array(self.portfolio_returns_history))
            ) if len(self.portfolio_returns_history) > 0 else 0.0,
        }

        # MHV reward vector (5 heads, aligned with SingleStockDayEnv)
        # Head 0: Return (annualized_return + terminal_reward)
        # Head 1: Risk (downside_risk + drawdown_penalty) - negative
        # Head 2: Alpha (differential_return + terminal_diff_reward)
        # Head 3: Efficiency (placeholder, Portfolio doesn't use Treynor)
        # Head 4: Cost (placeholder, transaction cost deducted implicitly in rebalance)
        reward_vector = np.array([
            self.w1 * normalized_return + terminal_reward,
            -(self.w2 * downside_risk + drawdown_penalty + uncertainty_penalty),
            self.w3 * differential_return + terminal_diff_reward,
            0.0,  # Placeholder for efficiency (Portfolio doesn't compute Treynor)
            0.0   # Placeholder for cost (transaction cost handled in execution)
        ], dtype=np.float32)

        return reward, reward_components, reward_vector

    def reset(self) -> None:
        """重置历史记录"""
        self.portfolio_returns_history = []
        self.market_returns_history = []
        self.benchmark_returns_history = []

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
