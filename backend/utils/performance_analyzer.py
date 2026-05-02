"""
Performance Analyzer Module

This module provides tools for analyzing trading strategy performance,
including return calculations, risk metrics, and trade statistics.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import math


@dataclass
class PerformanceMetrics:
    """
    Data class to store calculated performance metrics.

    Attributes:
        total_return: Total return as a decimal (e.g., 0.15 for 15%)
        annualized_return: Annualized return rate
        max_drawdown: Maximum drawdown as a decimal
        sharpe_ratio: Sharpe ratio (risk-adjusted return)
        win_rate: Proportion of profitable trades
        num_trades: Total number of trades executed
    """
    total_return: float
    annualized_return: float
    max_drawdown: float
    sharpe_ratio: float
    win_rate: float
    num_trades: int


class PerformanceAnalyzer:
    """
    A class to analyze trading strategy performance metrics.

    This class provides methods to calculate various performance indicators
    including returns, risk metrics, drawdowns, and trade statistics.
    It is designed to work with equity curves and trade records from
    backtesting or live trading sessions.

    Attributes:
        equity_curve (List[float]): Time series of portfolio values.
        trades (List[dict]): List of trade records with profit/loss info.
        risk_free_rate (float): Annual risk-free rate for Sharpe calculation.
        trading_days_per_year (int): Number of trading days in a year.

    Example:
        >>> analyzer = PerformanceAnalyzer(
        ...     equity_curve=[10000, 10500, 10200, 10800, 11000],
        ...     trades=[{'profit': 500}, {'profit': -300}, {'profit': 600}]
        ... )
        >>> metrics = analyzer.calculate_all_metrics()
        >>> print(f"Total Return: {metrics.total_return:.2%}")
    """

    def __init__(
        self,
        equity_curve: List[float],
        trades: Optional[List[dict]] = None,
        risk_free_rate: float = 0.02,
        trading_days_per_year: int = 252
    ):
        """
        Initialize the PerformanceAnalyzer with trading data.

        Args:
            equity_curve: A list of portfolio equity values over time.
                         Each value represents the total portfolio value
                         at a specific point in time.
            trades: Optional list of trade dictionaries. Each trade should
                   contain at least a 'profit' key with the profit/loss amount.
                   Default is None (empty trade list).
            risk_free_rate: Annual risk-free rate used for Sharpe ratio
                           calculation. Default is 0.02 (2%).
            trading_days_per_year: Number of trading days per year for
                                  annualization. Default is 252.

        Raises:
            ValueError: If equity_curve is empty or contains non-positive values.

        Note:
            The equity_curve should be ordered chronologically from oldest
            to newest. At minimum, two data points are required for most
            calculations.
        """
        if not equity_curve:
            raise ValueError("Equity curve cannot be empty")
        if any(v <= 0 for v in equity_curve):
            raise ValueError("Equity values must be positive")

        self.equity_curve = equity_curve
        self.trades = trades or []
        self.risk_free_rate = risk_free_rate
        self.trading_days_per_year = trading_days_per_year

    def calculate_total_return(self) -> float:
        """
        Calculate the total return from the equity curve.

        Total return is calculated as the percentage change from the
        initial equity to the final equity in the series.

        Returns:
            float: Total return as a decimal (e.g., 0.15 represents 15%).

        Example:
            >>> analyzer = PerformanceAnalyzer([10000, 11000])
            >>> analyzer.calculate_total_return()
            0.1  # 10% return

        Note:
            This is a simple return calculation that does not account
            for intermediate cash flows or time-weighted returns.
        """
        initial_equity = self.equity_curve[0]
        final_equity = self.equity_curve[-1]
        return (final_equity - initial_equity) / initial_equity

    def calculate_annualized_return(self) -> float:
        """
        Calculate the annualized (Compound Annual Growth Rate) return.

        This method computes the CAGR based on the total return and
        the number of trading periods in the equity curve. It assumes
        each data point represents one trading day.

        Returns:
            float: Annualized return as a decimal.

        Example:
            >>> # 10% return over 252 trading days (1 year)
            >>> analyzer = PerformanceAnalyzer([10000, 11000] + [11000] * 251)
            >>> annualized = analyzer.calculate_annualized_return()

        Note:
            If there are fewer than 2 trading days, returns 0.0 to avoid
            division by zero. The formula used is:
            CAGR = (Final/Initial)^(252/days) - 1
        """
        if len(self.equity_curve) < 2:
            return 0.0

        total_return = self.calculate_total_return()
        num_days = len(self.equity_curve) - 1  # Number of periods

        if num_days == 0:
            return 0.0

        # Calculate CAGR
        growth_factor = 1 + total_return
        annualized = math.pow(
            growth_factor,
            self.trading_days_per_year / num_days
        ) - 1

        return annualized

    def calculate_max_drawdown(self) -> float:
        """
        Calculate the maximum drawdown from the equity curve.

        Maximum drawdown measures the largest peak-to-trough decline
        in portfolio value during the analysis period. It represents
        the worst possible loss an investor could have experienced.

        Returns:
            float: Maximum drawdown as a decimal (e.g., 0.20 represents 20%).

        Example:
            >>> analyzer = PerformanceAnalyzer([100, 120, 90, 110])
            >>> analyzer.calculate_max_drawdown()
            0.25  # 25% drawdown from 120 to 90

        Note:
            A drawdown of 0.0 means the strategy never experienced a loss
            from any peak. The calculation uses running maximum to find
            peaks and compares each point to the highest peak seen so far.
        """
        if len(self.equity_curve) < 2:
            return 0.0

        peak = self.equity_curve[0]
        max_drawdown = 0.0

        for equity in self.equity_curve:
            if equity > peak:
                peak = equity

            drawdown = (peak - equity) / peak
            if drawdown > max_drawdown:
                max_drawdown = drawdown

        return max_drawdown

    def calculate_sharpe_ratio(self) -> float:
        """
        Calculate the Sharpe ratio of the strategy.

        The Sharpe ratio measures risk-adjusted return by dividing
        the excess return (above risk-free rate) by the standard
        deviation of returns.

        Returns:
            float: Sharpe ratio. Higher values indicate better
                  risk-adjusted performance.

        Example:
            >>> analyzer = PerformanceAnalyzer(
            ...     [100, 102, 101, 103, 105, 104, 106]
            ... )
            >>> sharpe = analyzer.calculate_sharpe_ratio()

        Note:
            Returns 0.0 if there are insufficient data points or if
            standard deviation is zero. The calculation:
            1. Computes daily returns
            2. Annualizes mean return and standard deviation
            3. Sharpe = (Annualized Return - Risk-Free Rate) / Annualized Std Dev
        """
        if len(self.equity_curve) < 3:
            return 0.0

        # Calculate daily returns
        returns = []
        for i in range(1, len(self.equity_curve)):
            daily_return = (
                self.equity_curve[i] - self.equity_curve[i - 1]
            ) / self.equity_curve[i - 1]
            returns.append(daily_return)

        # Calculate mean and standard deviation
        mean_return = sum(returns) / len(returns)

        variance = sum((r - mean_return) ** 2 for r in returns) / len(returns)
        std_return = math.sqrt(variance)

        if std_return == 0:
            return 0.0

        # Annualize
        annualized_mean = mean_return * self.trading_days_per_year
        annualized_std = std_return * math.sqrt(self.trading_days_per_year)

        # Calculate Sharpe ratio
        daily_risk_free = self.risk_free_rate / self.trading_days_per_year
        excess_return = annualized_mean - self.risk_free_rate

        sharpe = excess_return / annualized_std
        return sharpe

    def calculate_win_rate(self) -> float:
        """
        Calculate the win rate from trade records.

        Win rate is the proportion of trades that resulted in a profit.
        This metric helps assess the consistency of the trading strategy.

        Returns:
            float: Win rate as a decimal between 0 and 1.
                  Returns 0.0 if no trades have been recorded.

        Example:
            >>> analyzer = PerformanceAnalyzer(
            ...     [10000],
            ...     [{'profit': 100}, {'profit': -50}, {'profit': 75}]
            ... )
            >>> analyzer.calculate_win_rate()
            0.66666...  # 2 out of 3 trades were profitable

        Note:
            A trade is considered a "win" if its profit is strictly positive.
            Break-even trades (profit == 0) are counted as losses.
            If the trades list is empty, returns 0.0.
        """
        if not self.trades:
            return 0.0

        winning_trades = sum(
            1 for trade in self.trades
            if trade.get('profit', 0) > 0
        )

        return winning_trades / len(self.trades)

    def calculate_all_metrics(self) -> PerformanceMetrics:
        """
        Calculate all performance metrics and return them as a structured object.

        This method aggregates all individual metric calculations into
        a single PerformanceMetrics dataclass for easy access and reporting.

        Returns:
            PerformanceMetrics: A dataclass containing all calculated metrics:
                - total_return: Total portfolio return
                - annualized_return: Annualized CAGR
                - max_drawdown: Maximum peak-to-trough decline
                - sharpe_ratio: Risk-adjusted return metric
                - win_rate: Proportion of profitable trades
                - num_trades: Total number of trades

        Example:
            >>> analyzer = PerformanceAnalyzer(
            ...     equity_curve=[10000, 10500, 10200, 10800, 11000],
            ...     trades=[{'profit': 500}, {'profit': -300}, {'profit': 600}]
            ... )
            >>> metrics = analyzer.calculate_all_metrics()
            >>> print(f"Sharpe Ratio: {metrics.sharpe_ratio:.2f}")
            >>> print(f"Max Drawdown: {metrics.max_drawdown:.2%}")

        Note:
            This method calls all individual calculation methods,
            so any errors in those methods will propagate here.
        """
        return PerformanceMetrics(
            total_return=self.calculate_total_return(),
            annualized_return=self.calculate_annualized_return(),
            max_drawdown=self.calculate_max_drawdown(),
            sharpe_ratio=self.calculate_sharpe_ratio(),
            win_rate=self.calculate_win_rate(),
            num_trades=len(self.trades)
        )
