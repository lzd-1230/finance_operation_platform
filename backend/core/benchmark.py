"""
Benchmark - 基准策略计算（共享层）

支持 Buy & Hold 等基准策略计算。
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd


class BuyAndHoldBenchmark:
    """Buy & Hold 基准策略"""

    def __init__(self):
        """初始化 Buy & Hold 基准"""
        self.initial_capital: float = 0.0
        self.benchmark_shares: float = 0.0
        self.benchmark_asset: float = 0.0
        self.prev_benchmark_asset: float = 0.0
        self.initial_price: float = 0.0

    def init_single_stock(self, initial_capital: float, price: float) -> None:
        """
        单股票 B&H 初始化（SingleStockEnv 用）

        Args:
            initial_capital: 初始资金
            price: 初始价格
        """
        self.initial_capital = initial_capital
        self.initial_price = price

        if price > 0:
            self.benchmark_shares = initial_capital / price
        else:
            self.benchmark_shares = 0.0

        self.benchmark_asset = initial_capital
        self.prev_benchmark_asset = initial_capital

    def init_equal_weight(self, initial_capital: float,
                          prices: Dict[str, float]) -> Dict[str, float]:
        """
        等权 B&H 初始化（PortfolioEnv 用）

        Args:
            initial_capital: 初始资金
            prices: 股票价格字典 {stock_code: price}

        Returns:
            持仓字典 {stock_code: shares}
        """
        self.initial_capital = initial_capital

        valid_prices = {
            code: float(price)
            for code, price in prices.items()
            if price is not None and float(price) > 0
        }
        n_stocks = len(valid_prices)
        if n_stocks == 0:
            return {}

        capital_per_stock = initial_capital / n_stocks
        positions = {}
        total_invested = 0.0

        for code, price in prices.items():
            price = float(price or 0.0)
            if price > 0:
                shares = capital_per_stock / price
                positions[code] = shares
                total_invested += shares * price
            else:
                positions[code] = 0.0

        self.benchmark_shares = total_invested / np.mean(list(valid_prices.values())) if valid_prices else 0
        self.benchmark_asset = initial_capital
        self.prev_benchmark_asset = initial_capital

        return positions

    def update(self, current_price: float) -> float:
        """
        更新单股票 B&H 资产价值

        Args:
            current_price: 当前价格

        Returns:
            当前资产价值
        """
        self.prev_benchmark_asset = self.benchmark_asset
        self.benchmark_asset = self.benchmark_shares * current_price
        return self.benchmark_asset

    def update_portfolio(self, prices: Dict[str, float],
                         positions: Dict[str, float]) -> float:
        """
        更新组合 B&H 资产价值

        Args:
            prices: 当前价格字典
            positions: 持仓字典

        Returns:
            当前资产价值
        """
        self.prev_benchmark_asset = self.benchmark_asset
        self.benchmark_asset = 0.0

        for code, shares in positions.items():
            price = prices.get(code, 0.0)
            self.benchmark_asset += shares * price

        return self.benchmark_asset

    def get_current_value(self) -> float:
        """
        获取当前资产价值

        Returns:
            当前资产价值
        """
        return self.benchmark_asset

    def get_return(self) -> float:
        """
        获取当前收益率

        Returns:
            收益率（小数形式）
        """
        if self.initial_capital <= 0:
            return 0.0
        return (self.benchmark_asset - self.initial_capital) / self.initial_capital

    def get_period_return(self) -> float:
        """
        获取上一期收益率

        Returns:
            上期收益率（小数形式）
        """
        if self.prev_benchmark_asset <= 0:
            return 0.0
        return (self.benchmark_asset - self.prev_benchmark_asset) / self.prev_benchmark_asset

    def reset(self) -> None:
        """重置基准状态"""
        self.initial_capital = 0.0
        self.benchmark_shares = 0.0
        self.benchmark_asset = 0.0
        self.prev_benchmark_asset = 0.0
        self.initial_price = 0.0


class MarketCapWeightedBenchmark:
    """市值加权基准策略"""

    def __init__(self):
        """初始化市值加权基准"""
        self.initial_capital: float = 0.0
        self.positions: Dict[str, float] = {}
        self.current_asset: float = 0.0
        self.prev_asset: float = 0.0
        self.market_caps: Dict[str, float] = {}

    def init(self, initial_capital: float,
             market_caps: Dict[str, float],
             prices: Dict[str, float]) -> Dict[str, float]:
        """
        初始化市值加权持仓

        Args:
            initial_capital: 初始资金
            market_caps: 市值字典 {stock_code: market_cap}
            prices: 价格字典 {stock_code: price}

        Returns:
            持仓字典 {stock_code: shares}
        """
        self.initial_capital = initial_capital
        self.market_caps = market_caps

        total_market_cap = sum(market_caps.values())
        if total_market_cap <= 0:
            return {}

        self.positions = {}
        for code, cap in market_caps.items():
            weight = cap / total_market_cap
            capital_allocation = initial_capital * weight
            price = prices.get(code, 0.0)

            if price > 0:
                self.positions[code] = capital_allocation / price
            else:
                self.positions[code] = 0.0

        self.current_asset = initial_capital
        self.prev_asset = initial_capital

        return self.positions

    def update(self, prices: Dict[str, float]) -> float:
        """
        更新资产价值

        Args:
            prices: 当前价格字典

        Returns:
            当前资产价值
        """
        self.prev_asset = self.current_asset
        self.current_asset = 0.0

        for code, shares in self.positions.items():
            price = prices.get(code, 0.0)
            self.current_asset += shares * price

        return self.current_asset

    def get_return(self) -> float:
        """获取累计收益率"""
        if self.initial_capital <= 0:
            return 0.0
        return (self.current_asset - self.initial_capital) / self.initial_capital

    def get_period_return(self) -> float:
        """获取上期收益率"""
        if self.prev_asset <= 0:
            return 0.0
        return (self.current_asset - self.prev_asset) / self.prev_asset


class BenchmarkComparator:
    """基准比较器"""

    def __init__(self):
        """初始化比较器"""
        self.strategy_returns: List[float] = []
        self.benchmark_returns: List[float] = []
        self.strategy_assets: List[float] = []
        self.benchmark_assets: List[float] = []

    def record(self, strategy_asset: float, benchmark_asset: float) -> None:
        """
        记录资产价值

        Args:
            strategy_asset: 策略资产
            benchmark_asset: 基准资产
        """
        self.strategy_assets.append(strategy_asset)
        self.benchmark_assets.append(benchmark_asset)

        # Calculate returns
        if len(self.strategy_assets) > 1:
            strat_return = (strategy_asset - self.strategy_assets[-2]) / self.strategy_assets[-2]
            bench_return = (benchmark_asset - self.benchmark_assets[-2]) / self.benchmark_assets[-2]
            self.strategy_returns.append(strat_return)
            self.benchmark_returns.append(bench_return)

    def get_excess_return(self) -> float:
        """
        获取超额收益

        Returns:
            超额收益率
        """
        if not self.strategy_assets or not self.benchmark_assets:
            return 0.0

        strategy_total = (self.strategy_assets[-1] - self.strategy_assets[0]) / self.strategy_assets[0]
        benchmark_total = (self.benchmark_assets[-1] - self.benchmark_assets[0]) / self.benchmark_assets[0]

        return strategy_total - benchmark_total

    def get_tracking_error(self) -> float:
        """
        获取跟踪误差

        Returns:
            跟踪误差
        """
        if len(self.strategy_returns) < 2:
            return 0.0

        active_returns = np.array(self.strategy_returns) - np.array(self.benchmark_returns)
        return np.std(active_returns) * np.sqrt(252)  # Annualized

    def get_information_ratio(self) -> float:
        """
        获取信息比率

        Returns:
            信息比率
        """
        tracking_error = self.get_tracking_error()
        if tracking_error < 1e-10:
            return 0.0

        excess_return = self.get_excess_return()
        return excess_return / tracking_error

    def reset(self) -> None:
        """重置记录"""
        self.strategy_returns = []
        self.benchmark_returns = []
        self.strategy_assets = []
        self.benchmark_assets = []


def create_benchmark(benchmark_type: str = "buy_and_hold", **kwargs) -> object:
    """
    工厂函数：创建基准策略实例

    Args:
        benchmark_type: 基准类型 ("buy_and_hold", "market_cap_weighted")
        **kwargs: 额外参数

    Returns:
        基准策略实例
    """
    if benchmark_type == "buy_and_hold":
        return BuyAndHoldBenchmark()
    elif benchmark_type == "market_cap_weighted":
        return MarketCapWeightedBenchmark()
    else:
        raise ValueError(f"Unknown benchmark type: {benchmark_type}")
