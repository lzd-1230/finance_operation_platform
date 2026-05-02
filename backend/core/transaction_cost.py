"""
TransactionCostCalculator - 交易成本计算（共享层）

支持单笔交易成本和再平衡成本计算。
"""

from typing import Dict, Tuple
import numpy as np


class TransactionCostCalculator:
    """交易成本计算（共享层）"""

    def __init__(self, fee_rate: float = 0.001, min_fee: float = 0.0):
        """
        初始化交易成本计算器

        Args:
            fee_rate: 手续费率（默认 0.1%）
            min_fee: 最低手续费
        """
        self.fee_rate = fee_rate
        self.min_fee = min_fee

    def calculate_cost(self, shares: int, price: float) -> float:
        """
        计算单笔交易成本

        Args:
            shares: 交易股数
            price: 股票价格

        Returns:
            交易成本
        """
        if shares <= 0 or price <= 0:
            return 0.0

        cost = shares * price * self.fee_rate
        return max(cost, self.min_fee)

    def calculate_cost_value(self, trade_value: float) -> float:
        """
        按交易金额计算成本

        Args:
            trade_value: 交易金额

        Returns:
            交易成本
        """
        if trade_value <= 0:
            return 0.0

        cost = trade_value * self.fee_rate
        return max(cost, self.min_fee)

    def calculate_rebalance_cost(
        self,
        current_positions: Dict[str, int],
        target_positions: Dict[str, int],
        prices: Dict[str, float]
    ) -> float:
        """
        计算再平衡总成本（PortfolioEnv 用）

        Args:
            current_positions: 当前持仓 {stock_code: shares}
            target_positions: 目标持仓 {stock_code: shares}
            prices: 当前价格 {stock_code: price}

        Returns:
            总交易成本
        """
        total_cost = 0.0

        # Get all stocks
        all_stocks = set(current_positions.keys()) | set(target_positions.keys())

        for stock in all_stocks:
            current_shares = current_positions.get(stock, 0)
            target_shares = target_positions.get(stock, 0)
            price = prices.get(stock, 0.0)

            if price <= 0:
                continue

            # Calculate shares to trade
            shares_to_trade = abs(target_shares - current_shares)

            if shares_to_trade > 0:
                cost = self.calculate_cost(shares_to_trade, price)
                total_cost += cost

        return total_cost

    def calculate_rebalance_cost_by_weight(
        self,
        current_weights: Dict[str, float],
        target_weights: Dict[str, float],
        total_value: float,
        prices: Dict[str, float]
    ) -> Tuple[float, Dict[str, int]]:
        """
        按权重计算再平衡成本和目标持仓

        Args:
            current_weights: 当前权重 {stock_code: weight}
            target_weights: 目标权重 {stock_code: weight}
            total_value: 总资产
            prices: 当前价格 {stock_code: price}

        Returns:
            Tuple of (total_cost, target_positions)
        """
        total_cost = 0.0
        target_positions = {}

        all_stocks = set(current_weights.keys()) | set(target_weights.keys())

        for stock in all_stocks:
            target_weight = target_weights.get(stock, 0.0)
            price = prices.get(stock, 0.0)

            if price <= 0:
                target_positions[stock] = 0
                continue

            # Calculate target shares
            target_value = total_value * target_weight
            target_shares = int(target_value / price)
            target_positions[stock] = target_shares

            # Calculate cost
            current_shares = int(total_value * current_weights.get(stock, 0.0) / price) if price > 0 else 0
            shares_to_trade = abs(target_shares - current_shares)

            if shares_to_trade > 0:
                cost = self.calculate_cost(shares_to_trade, price)
                total_cost += cost

        return total_cost, target_positions

    def calculate_turnover(
        self,
        current_weights: np.ndarray,
        target_weights: np.ndarray
    ) -> float:
        """
        计算换手率

        Formula: Turnover = 0.5 * Σ |w_target - w_current|

        Args:
            current_weights: 当前权重数组
            target_weights: 目标权重数组

        Returns:
            换手率 (0-1)
        """
        if len(current_weights) != len(target_weights):
            raise ValueError("Weight arrays must have same length")

        turnover = 0.5 * np.sum(np.abs(target_weights - current_weights))
        return turnover

    def estimate_market_impact(
        self,
        shares: int,
        price: float,
        avg_daily_volume: float,
        impact_coefficient: float = 1.0
    ) -> float:
        """
        估计市场冲击成本（简化模型）

        Formula: Impact = coefficient * (shares / ADV) ^ 0.5

        Args:
            shares: 交易股数
            price: 股票价格
            avg_daily_volume: 平均日成交量
            impact_coefficient: 冲击系数

        Returns:
            冲击成本比例
        """
        if shares <= 0 or avg_daily_volume <= 0:
            return 0.0

        participation_rate = shares / avg_daily_volume
        impact = impact_coefficient * np.sqrt(participation_rate)

        # Cap at reasonable level
        return min(impact, 0.1)  # Max 10% impact

    def calculate_total_transaction_cost(
        self,
        shares: int,
        price: float,
        avg_daily_volume: float = 0.0,
        include_impact: bool = False
    ) -> float:
        """
        计算总交易成本（含可选的市场冲击）

        Args:
            shares: 交易股数
            price: 股票价格
            avg_daily_volume: 平均日成交量
            include_impact: 是否包含市场冲击

        Returns:
            总交易成本
        """
        # Base transaction cost
        base_cost = self.calculate_cost(shares, price)

        if not include_impact or avg_daily_volume <= 0:
            return base_cost

        # Market impact cost
        impact_ratio = self.estimate_market_impact(shares, price, avg_daily_volume)
        impact_cost = shares * price * impact_ratio

        return base_cost + impact_cost
