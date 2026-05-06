"""
RiskMetrics - 金融风险指标计算（共享层）

从 stock_day_env.py 提取的风险指标计算功能。
"""

import math
import numpy as np
from typing import List, Optional


class RiskMetrics:
    """金融风险指标计算（共享层）"""

    def __init__(self, risk_free_rate_annual: float = 0.03, reward_window: int = 20):
        """
        初始化 RiskMetrics

        Args:
            risk_free_rate_annual: 年化无风险利率（默认 3%）
            reward_window: 滚动窗口大小
        """
        self.risk_free_rate_annual = risk_free_rate_annual
        self.risk_free_rate_daily = risk_free_rate_annual / 252
        self.reward_window = reward_window

    @staticmethod
    def calculate_beta(portfolio_returns: np.ndarray,
                       market_returns: np.ndarray,
                       window: int = 20) -> float:
        """
        计算投资组合 Beta

        Formula: β_p = Cov(R_p, R_m) / Var(R_m)

        Args:
            portfolio_returns: 投资组合收益率数组
            market_returns: 市场收益率数组
            window: 滚动窗口大小

        Returns:
            Portfolio beta (default 1.0 if insufficient data)
        """
        if len(portfolio_returns) < 2 or len(market_returns) < 2:
            return 1.0

        # Use recent window
        p_returns = np.array(portfolio_returns[-window:])
        m_returns = np.array(market_returns[-window:])

        if len(p_returns) < 2:
            return 1.0

        # Calculate variance of market returns
        market_variance = np.var(m_returns, ddof=1)
        if market_variance < 1e-10:
            return 1.0

        # Calculate covariance
        covariance = np.cov(p_returns, m_returns)[0, 1]

        # Beta
        beta = covariance / market_variance

        # Clamp beta to reasonable range [0.3, 3.0]
        beta = max(0.3, min(3.0, beta))

        return beta

    @staticmethod
    def calculate_downside_risk(returns: np.ndarray,
                                threshold: float = 0.0,
                                scale: float = 2.0) -> float:
        """
        计算下行风险

        Formula: σ_down = sqrt(1/T * Σ max(0, -R_t)^2) / scale

        Args:
            returns: 收益率数组（小数形式，如 0.01 表示 1%）
            threshold: 阈值（默认 0）
            scale: 缩放因子

        Returns:
            Scaled downside deviation
        """
        if len(returns) < 2:
            return 0.0

        # Work in decimal form (same magnitude as input returns)
        returns_arr = np.array(returns)

        # Calculate squared negatives
        squared_negatives = []
        for r in returns_arr:
            if r < threshold:
                squared_negatives.append(r ** 2)
            else:
                squared_negatives.append(0.0)

        if not squared_negatives or sum(squared_negatives) == 0:
            return 0.0

        # Formula: sqrt(1/T * Σ max(0, -R_t)^2)
        mean_squared = sum(squared_negatives) / len(squared_negatives)
        downside_risk = mean_squared ** 0.5

        return downside_risk / scale

    def calculate_treynor_ratio(self,
                                portfolio_return: float,
                                beta: float,
                                annualized: bool = False) -> float:
        """
        计算 Treynor 比率

        Formula: T_ry = (R_p - R_f) / β

        Args:
            portfolio_return: 投资组合收益率
            beta: 投资组合 beta
            annualized: 是否年化

        Returns:
            Treynor ratio
        """
        risk_free_rate = self.risk_free_rate_annual if annualized else self.risk_free_rate_daily * 100

        if beta > 0.1:
            treynor = (portfolio_return - risk_free_rate) / beta
        else:
            treynor = portfolio_return - risk_free_rate

        # Clamp to reasonable range
        return max(-10.0, min(10.0, treynor))

    @staticmethod
    def calculate_sharpe_ratio(returns: np.ndarray,
                               risk_free_rate_annual: float = 0.03,
                               window: Optional[int] = None) -> float:
        """
        计算 Sharpe 比率

        Formula: S = (R_p - R_f) / σ_p

        Args:
            returns: 收益率数组
            risk_free_rate_annual: 年化无风险利率
            window: 滚动窗口大小

        Returns:
            Sharpe ratio
        """
        if len(returns) < 2:
            return 0.0

        if window:
            returns = returns[-window:]

        returns = np.array(returns)
        risk_free_daily = risk_free_rate_annual / 252

        excess_returns = returns - risk_free_daily
        std = np.std(returns)

        if std < 1e-10:
            return 0.0

        sharpe = np.mean(excess_returns) / std * np.sqrt(252)  # Annualized
        return sharpe

    @staticmethod
    def calculate_max_drawdown(equity_curve: np.ndarray) -> float:
        """
        计算最大回撤

        Args:
            equity_curve: 权益曲线数组

        Returns:
            最大回撤比例 (0-1)
        """
        if len(equity_curve) < 2:
            return 0.0

        peak = np.maximum.accumulate(equity_curve)
        drawdown = (peak - equity_curve) / peak
        return np.max(drawdown)

    @staticmethod
    def calculate_calmar_ratio(returns: np.ndarray,
                               max_drawdown: float) -> float:
        """
        计算 Calmar 比率

        Formula: C = Annualized Return / Max Drawdown

        Args:
            returns: 收益率数组
            max_drawdown: 最大回撤

        Returns:
            Calmar ratio
        """
        if max_drawdown < 1e-10 or len(returns) < 2:
            return 0.0

        annualized_return = np.mean(returns) * 252
        return annualized_return / max_drawdown

    @staticmethod
    def calculate_hhi(weights: np.ndarray) -> float:
        """
        计算 Herfindahl-Hirschman Index（集中度指标）

        Formula: HHI = Σ w_i^2

        Args:
            weights: 权重数组

        Returns:
            HHI 值 (1/N to 1)
        """
        weights = np.array(weights)
        if len(weights) == 0 or np.sum(weights) == 0:
            return 0.0

        # Normalize weights
        weights = weights / np.sum(weights)
        return np.sum(weights ** 2)

    @staticmethod
    def calculate_concentration_penalty(weights: np.ndarray,
                                        target_hhi: float = 0.2) -> float:
        """
        计算集中度惩罚

        Args:
            weights: 权重数组
            target_hhi: 目标 HHI（等权组合的 HHI ≈ 1/N）

        Returns:
            集中度惩罚值
        """
        hhi = RiskMetrics.calculate_hhi(weights)
        # Penalty increases as HHI exceeds target
        penalty = max(0, hhi - target_hhi)
        return penalty

    @staticmethod
    def calculate_sortino_ratio(returns: np.ndarray,
                                risk_free_rate_annual: float = 0.03) -> float:
        """
        计算 Sortino 比率（使用下行标准差）

        Formula: S = (R_p - R_f) / σ_down

        Args:
            returns: 收益率数组
            risk_free_rate_annual: 年化无风险利率

        Returns:
            Sortino ratio
        """
        if len(returns) < 2:
            return 0.0

        risk_free_daily = risk_free_rate_annual / 252
        excess_return = np.mean(returns) - risk_free_daily

        # Calculate downside deviation
        downside_returns = returns[returns < 0]
        if len(downside_returns) == 0:
            return math.copysign(1e6, excess_return)

        downside_std = np.std(downside_returns)
        if downside_std < 1e-10:
            return math.copysign(1e6, excess_return)

        return excess_return / downside_std * np.sqrt(252)

    @staticmethod
    def calculate_information_ratio(portfolio_returns: np.ndarray,
                                    benchmark_returns: np.ndarray) -> float:
        """
        计算 Information Ratio

        Formula: IR = (R_p - R_b) / Tracking Error

        Args:
            portfolio_returns: 投资组合收益率
            benchmark_returns: 基准收益率

        Returns:
            Information ratio
        """
        if len(portfolio_returns) < 2 or len(benchmark_returns) < 2:
            return 0.0

        active_returns = np.array(portfolio_returns) - np.array(benchmark_returns)
        tracking_error = np.std(active_returns)

        if tracking_error < 1e-10:
            return 0.0

        return np.mean(active_returns) / tracking_error * np.sqrt(252)

    def calculate_portfolio_var(self,
                                returns: np.ndarray,
                                weights: np.ndarray,
                                confidence: float = 0.95) -> float:
        """
        计算投资组合 VaR (Value at Risk)

        Args:
            returns: 收益率矩阵 (T x N)
            weights: 权重向量 (N,)
            confidence: 置信水平

        Returns:
            VaR 值（负数表示损失）
        """
        if len(returns) < 2:
            return 0.0

        returns = np.array(returns)
        weights = np.array(weights)

        # Portfolio returns
        port_returns = np.dot(returns, weights)

        # Historical VaR
        var = np.percentile(port_returns, (1 - confidence) * 100)
        return var
