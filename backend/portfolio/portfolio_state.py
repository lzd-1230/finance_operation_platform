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
        all_codes = sorted(set(target_weights.keys()) | set(self.positions.keys()))
        desired_positions: Dict[str, int] = {}

        # 先按权重推导目标持仓（以当前总资产为预算基准）
        for code in all_codes:
            price = prices.get(code, 0.0)
            if price <= 0:
                desired_positions[code] = 0
                continue

            weight = max(0.0, float(target_weights.get(code, 0.0)))
            target_value = self.total_value * weight
            desired_positions[code] = int(target_value / price)

        def evaluate(candidate_positions: Dict[str, int]) -> Tuple[float, float, Dict[str, int]]:
            """Return (cash_after, total_cost, shares_traded) for a candidate rebalance."""
            total_cost_local = 0.0
            sell_proceeds = 0.0
            buy_value = 0.0
            shares_traded_local: Dict[str, int] = {}

            for code in all_codes:
                price = prices.get(code, 0.0)
                current_shares = int(self.positions.get(code, 0))
                target_shares = int(max(candidate_positions.get(code, 0), 0))
                delta_shares = target_shares - current_shares
                traded = abs(delta_shares)
                shares_traded_local[code] = traded

                if price <= 0:
                    continue
                if traded > 0:
                    total_cost_local += transaction_cost_calc.calculate_cost(traded, price)
                if delta_shares < 0:
                    sell_proceeds += (-delta_shares) * price
                elif delta_shares > 0:
                    buy_value += delta_shares * price

            cash_after_local = self.cash + sell_proceeds - buy_value - total_cost_local
            return cash_after_local, total_cost_local, shares_traded_local

        cash_after, total_cost, shares_traded = evaluate(desired_positions)

        # 若目标仓位超预算，仅按比例保留买入单，直到现金不为负
        if cash_after < -1e-8:
            buy_codes = [
                code for code in all_codes
                if desired_positions.get(code, 0) > int(self.positions.get(code, 0))
                and prices.get(code, 0.0) > 0
            ]

            # ratio=0: 保留卖出，取消新增买入
            fallback_positions = desired_positions.copy()
            for code in buy_codes:
                fallback_positions[code] = int(self.positions.get(code, 0))

            fb_cash, fb_cost, fb_trades = evaluate(fallback_positions)
            if fb_cash < -1e-8:
                # 连“只卖不买”都无法覆盖费用，跳过本次调仓
                return 0.0, {code: 0 for code in all_codes}, self.positions.copy()

            best_positions = fallback_positions
            best_cash = fb_cash
            best_cost = fb_cost
            best_trades = fb_trades

            lo = 0.0
            hi = 1.0
            for _ in range(24):
                mid = (lo + hi) / 2.0
                candidate = desired_positions.copy()
                for code in buy_codes:
                    current_shares = int(self.positions.get(code, 0))
                    target_shares = int(desired_positions.get(code, 0))
                    scaled_target = current_shares + int((target_shares - current_shares) * mid)
                    candidate[code] = scaled_target

                mid_cash, mid_cost, mid_trades = evaluate(candidate)
                if mid_cash >= -1e-8:
                    lo = mid
                    best_positions = candidate
                    best_cash = mid_cash
                    best_cost = mid_cost
                    best_trades = mid_trades
                else:
                    hi = mid

            desired_positions = best_positions
            cash_after = best_cash
            total_cost = best_cost
            shares_traded = best_trades

        # 应用最终持仓，确保资产守恒：total = cash + stock_value
        applied_positions = {
            code: int(shares)
            for code, shares in desired_positions.items()
            if int(shares) > 0
        }
        self.positions = applied_positions
        self.cash = max(0.0, float(cash_after))
        self.update_prices(prices)

        return float(total_cost), shares_traded, applied_positions.copy()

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
