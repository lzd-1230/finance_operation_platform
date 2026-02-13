"""
PortfolioState - 多股票持仓状态管理
"""

from typing import Dict, List, Tuple, Optional
import numpy as np


class PortfolioState:
    """多股票持仓状态管理"""

    def __init__(self, initial_cash: float = 1000000.0):
        """
        初始化组合状态

        Args:
            initial_cash: 初始现金
        """
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.positions: Dict[str, int] = {}  # {stock_code: shares}
        self.stock_values: Dict[str, float] = {}  # {stock_code: market_value}

        # Tracking
        self.total_value = initial_cash
        self.prev_total_value = initial_cash
        self.initial_total_value = initial_cash

        # History for metrics
        self.value_history: List[float] = [initial_cash]
        self.return_history: List[float] = []

    def reset(self, initial_cash: Optional[float] = None) -> None:
        """
        重置状态

        Args:
            initial_cash: 新的初始现金（可选）
        """
        if initial_cash is not None:
            self.initial_cash = initial_cash

        self.cash = self.initial_cash
        self.positions = {}
        self.stock_values = {}
        self.total_value = self.initial_cash
        self.prev_total_value = self.initial_cash
        self.initial_total_value = self.initial_cash
        self.value_history = [self.initial_cash]
        self.return_history = []

    def update_prices(self, prices: Dict[str, float]) -> float:
        """
        更新价格并重新计算资产价值

        Args:
            prices: 当前价格字典 {stock_code: price}

        Returns:
            新的总资产价值
        """
        self.prev_total_value = self.total_value
        self.stock_values = {}

        stock_value_total = 0.0
        for code, shares in self.positions.items():
            price = prices.get(code, 0.0)
            value = shares * price
            self.stock_values[code] = value
            stock_value_total += value

        self.total_value = self.cash + stock_value_total
        self.value_history.append(self.total_value)

        # Calculate return
        if self.prev_total_value > 0:
            daily_return = (self.total_value - self.prev_total_value) / self.prev_total_value
            self.return_history.append(daily_return)

        return self.total_value

    def get_weights(self, prices: Dict[str, float]) -> Dict[str, float]:
        """
        获取当前权重

        Args:
            prices: 当前价格字典

        Returns:
            权重字典 {stock_code: weight}
        """
        if self.total_value <= 0:
            return {code: 0.0 for code in self.positions.keys()}

        weights = {}
        for code in self.positions.keys():
            price = prices.get(code, 0.0)
            value = self.positions[code] * price
            weights[code] = value / self.total_value

        # Cash weight
        weights['CASH'] = self.cash / self.total_value
        return weights

    def get_position_value(self, stock_code: str, price: float) -> float:
        """
        获取某只股票的持仓市值

        Args:
            stock_code: 股票代码
            price: 当前价格

        Returns:
            持仓市值
        """
        shares = self.positions.get(stock_code, 0)
        return shares * price

    def get_position_weight(self, stock_code: str, price: float) -> float:
        """
        获取某只股票的持仓权重

        Args:
            stock_code: 股票代码
            price: 当前价格

        Returns:
            持仓权重
        """
        if self.total_value <= 0:
            return 0.0

        position_value = self.get_position_value(stock_code, price)
        return position_value / self.total_value

    def execute_rebalance(self,
                         target_weights: Dict[str, float],
                         prices: Dict[str, float],
                         transaction_cost_calc) -> Tuple[float, Dict[str, int], Dict[str, int]]:
        """
        执行再平衡交易

        Args:
            target_weights: 目标权重 {stock_code: weight} (不含现金)
            prices: 当前价格字典
            transaction_cost_calc: TransactionCostCalculator 实例

        Returns:
            Tuple of (total_cost, shares_traded, new_positions)
        """
        total_cost = 0.0
        shares_traded = {}
        new_positions = {}

        # Calculate target positions
        for code, weight in target_weights.items():
            price = prices.get(code, 0.0)
            if price <= 0:
                new_positions[code] = 0
                continue

            target_value = self.total_value * weight
            target_shares = int(target_value / price)
            new_positions[code] = target_shares

            # Calculate current shares
            current_shares = self.positions.get(code, 0)
            shares_to_trade = abs(target_shares - current_shares)
            shares_traded[code] = shares_to_trade

            # Calculate cost
            if shares_to_trade > 0:
                cost = transaction_cost_calc.calculate_cost(shares_to_trade, price)
                total_cost += cost

        # Update positions and cash
        if total_cost < self.cash:
            self.positions = new_positions.copy()
            self.cash -= total_cost

            # Recalculate total value after costs
            self.update_prices(prices)
        else:
            # Not enough cash for transaction costs, skip rebalance
            total_cost = 0.0
            shares_traded = {code: 0 for code in target_weights.keys()}

        return total_cost, shares_traded, new_positions

    def get_portfolio_return(self) -> float:
        """
        获取当前收益率

        Returns:
            收益率（小数形式）
        """
        if self.initial_total_value <= 0:
            return 0.0
        return (self.total_value - self.initial_total_value) / self.initial_total_value

    def get_period_return(self) -> float:
        """
        获取上一期收益率

        Returns:
            上期收益率（小数形式）
        """
        if self.prev_total_value <= 0:
            return 0.0
        return (self.total_value - self.prev_total_value) / self.prev_total_value

    def get_cash_ratio(self) -> float:
        """
        获取现金比例

        Returns:
            现金占总资产比例
        """
        if self.total_value <= 0:
            return 0.0
        return self.cash / self.total_value

    def get_stock_codes(self) -> List[str]:
        """
        获取所有股票代码

        Returns:
            股票代码列表
        """
        return list(self.positions.keys())

    def to_dict(self) -> Dict:
        """
        转换为字典

        Returns:
            状态字典
        """
        return {
            'cash': self.cash,
            'positions': self.positions.copy(),
            'stock_values': self.stock_values.copy(),
            'total_value': self.total_value,
            'initial_cash': self.initial_cash,
            'portfolio_return': self.get_portfolio_return(),
            'cash_ratio': self.get_cash_ratio(),
        }
