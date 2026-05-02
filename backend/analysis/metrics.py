"""
Metrics calculation for trading performance analysis.
"""

from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np


class MetricsCalculator:
    """Calculate trading performance metrics."""
    
    @staticmethod
    def calculate_returns(prices: pd.Series) -> pd.Series:
        """Calculate daily returns."""
        return prices.pct_change().fillna(0)
    
    @staticmethod
    def calculate_cumulative_returns(prices: pd.Series) -> pd.Series:
        """Calculate cumulative returns."""
        returns = MetricsCalculator.calculate_returns(prices)
        return (1 + returns).cumprod() - 1
    
    @staticmethod
    def calculate_sharpe_ratio(
        returns: pd.Series,
        risk_free_rate: float = 0.02,
        periods: int = 252
    ) -> float:
        """
        Calculate Sharpe ratio.
        
        Args:
            returns: Daily returns series
            risk_free_rate: Annual risk-free rate
            periods: Trading periods per year
            
        Returns:
            Sharpe ratio
        """
        if returns.std() == 0:
            return 0
        
        excess_returns = returns - risk_free_rate / periods
        return np.sqrt(periods) * excess_returns.mean() / returns.std()
    
    @staticmethod
    def calculate_max_drawdown(prices: pd.Series) -> float:
        """
        Calculate maximum drawdown.
        
        Args:
            prices: Price or asset value series
            
        Returns:
            Maximum drawdown as a percentage
        """
        cummax = prices.cummax()
        drawdown = (prices - cummax) / cummax
        return drawdown.min()
    
    @staticmethod
    def calculate_annual_return(
        initial_value: float,
        final_value: float,
        days: int
    ) -> float:
        """Calculate annualized return."""
        if initial_value <= 0 or days <= 0:
            return 0
        
        total_return = final_value / initial_value - 1
        annual_return = (1 + total_return) ** (252 / days) - 1
        return annual_return
    
    @staticmethod
    def calculate_volatility(
        returns: pd.Series,
        periods: int = 252
    ) -> float:
        """Calculate annualized volatility."""
        return returns.std() * np.sqrt(periods)
    
    @staticmethod
    def calculate_sortino_ratio(
        returns: pd.Series,
        risk_free_rate: float = 0.02,
        periods: int = 252
    ) -> float:
        """
        Calculate Sortino ratio (downside deviation).
        
        Args:
            returns: Daily returns series
            risk_free_rate: Annual risk-free rate
            periods: Trading periods per year
            
        Returns:
            Sortino ratio
        """
        excess_returns = returns - risk_free_rate / periods
        downside_returns = excess_returns[excess_returns < 0]
        
        if len(downside_returns) == 0 or downside_returns.std() == 0:
            return 0
        
        return np.sqrt(periods) * excess_returns.mean() / downside_returns.std()
    
    @staticmethod
    def calculate_calmar_ratio(
        annual_return: float,
        max_drawdown: float
    ) -> float:
        """Calculate Calmar ratio."""
        if max_drawdown == 0:
            return 0
        return annual_return / abs(max_drawdown)
    
    @classmethod
    def calculate_all_metrics(
        cls,
        asset_values: pd.Series,
        initial_value: float
    ) -> Dict[str, float]:
        """
        Calculate all performance metrics.
        
        Args:
            asset_values: Series of asset values
            initial_value: Initial portfolio value
            
        Returns:
            Dictionary of all metrics
        """
        returns = asset_values.pct_change().fillna(0)
        days = len(asset_values)
        final_value = asset_values.iloc[-1]
        
        return {
            'total_return': (final_value / initial_value - 1) * 100,
            'annual_return': cls.calculate_annual_return(initial_value, final_value, days) * 100,
            'sharpe_ratio': cls.calculate_sharpe_ratio(returns),
            'sortino_ratio': cls.calculate_sortino_ratio(returns),
            'max_drawdown': cls.calculate_max_drawdown(asset_values) * 100,
            'volatility': cls.calculate_volatility(returns) * 100,
            'calmar_ratio': cls.calculate_calmar_ratio(
                cls.calculate_annual_return(initial_value, final_value, days),
                cls.calculate_max_drawdown(asset_values)
            ),
            'final_value': final_value,
            'trading_days': days
        }


class WinRateAnalyzer:
    """Analyze trading win rates."""
    
    def __init__(self, future_days: int = 2):
        """
        Initialize analyzer.
        
        Args:
            future_days: Days ahead to look for calculating future price
        """
        self.future_days = future_days
    
    def prepare_data(self, df: pd.DataFrame, close_col: str = '收盘') -> pd.DataFrame:
        """
        Prepare data with future average price.
        
        Args:
            df: Input DataFrame
            close_col: Close price column name
            
        Returns:
            DataFrame with future average price
        """
        df = df.copy()
        df['futureAvgPrice'] = df[close_col].shift(-self.future_days).rolling(
            window=self.future_days
        ).mean()
        return df
    
    def calculate_win_rate(
        self,
        df: pd.DataFrame,
        close_col: str = '收盘'
    ) -> Dict[str, Any]:
        """
        Calculate trading win rate.
        
        Args:
            df: DataFrame with action and price columns
            close_col: Close price column name
            
        Returns:
            Dictionary with win rate metrics
        """
        df = df.copy()
        
        # Determine what the agent did
        df['do'] = 0
        df.loc[df['action'].between(0, 10), 'do'] = 1  # Buy
        df.loc[df['action'].between(11, 20), 'do'] = 2  # Sell
        
        # Determine what should have been done
        df['shouldDo'] = 0
        df.loc[df['futureAvgPrice'] >= df[close_col], 'shouldDo'] = 1  # Should buy
        df.loc[df[close_col] > df['futureAvgPrice'], 'shouldDo'] = 2  # Should sell
        
        # Calculate metrics
        buy_sum = (df['do'] == 1).sum()
        sell_sum = (df['do'] == 2).sum()
        should_buy = (df['shouldDo'] == 1).sum()
        should_sell = (df['shouldDo'] == 2).sum()
        
        buy_right = ((df['do'] == 1) & (df['shouldDo'] == 1)).sum()
        sell_right = ((df['do'] == 2) & (df['shouldDo'] == 2)).sum()
        
        total = should_buy + should_sell
        win_rate = round((buy_right + sell_right) / total * 100, 3) if total > 0 else 0
        buy_win_rate = round(buy_right / buy_sum * 100, 3) if buy_sum > 0 else 0
        sell_win_rate = round(sell_right / sell_sum * 100, 3) if sell_sum > 0 else 0
        
        return {
            'buyRightN': int(buy_right),
            'buyActionS': int(buy_sum),
            'shouldBuyN': int(should_buy),
            'sellRightN': int(sell_right),
            'sellActionS': int(sell_sum),
            'shouldSellN': int(should_sell),
            'winRate': win_rate,
            'buyWinRate': buy_win_rate,
            'sellWinRate': sell_win_rate
        }
    
    def analyze_segments(
        self,
        df: pd.DataFrame,
        n_segments: int = 100,
        seq_length: int = 10,
        reward_day: int = 2,
        close_col: str = '收盘'
    ) -> pd.DataFrame:
        """
        Analyze win rates across time segments.
        
        Args:
            df: Input DataFrame
            n_segments: Number of segments to divide data into
            seq_length: Sequence length (for trimming)
            reward_day: Reward calculation days (for trimming)
            close_col: Close price column name
            
        Returns:
            DataFrame with win rates for each segment
        """
        # Trim data
        df = df.iloc[seq_length - 1: -reward_day - 2].copy()
        
        # Prepare future price
        df = self.prepare_data(df, close_col)
        
        # Divide into segments
        df['group'] = pd.cut(df.index, bins=n_segments, labels=False)
        
        results = []
        for _, group_df in df.groupby('group'):
            result = self.calculate_win_rate(group_df, close_col)
            results.append(result)
        
        return pd.DataFrame(results)


if __name__ == "__main__":
    # Test metrics calculator
    import numpy as np
    
    # Generate sample data
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=252)
    prices = 100 * (1 + np.random.randn(252).cumsum() * 0.02)
    asset_series = pd.Series(prices, index=dates)
    
    # Calculate metrics
    metrics = MetricsCalculator.calculate_all_metrics(asset_series, 100)
    print("Performance Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
