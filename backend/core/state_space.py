"""
Centralized State Space Configuration.

This module provides a unified configuration for state normalization
used across training, backtesting, and prediction modules.

All scaling constants and column categorizations are defined here
to ensure consistency across the entire system.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field


@dataclass
class ScalingConfig:
    """
    Centralized scaling constants for state normalization.

    All modules (training, backtest, prediction) should use these
    constants to ensure consistent state representation.
    """
    # Price-related columns: scale to ~0.01-0.1 range for typical stock prices
    PRICE_SCALE: float = 2 ** -6       # 1/64 ≈ 0.015625

    # Volume columns: use signed log1p compression, then scale to a small range.
    VOLUME_SCALE: float = 0.1

    # Amount (成交额): use signed log1p compression, then scale to a small range.
    AMOUNT_SCALE: float = 0.1

    # MACD: typically small values around 0
    MACD_SCALE: float = 2 ** -2        # 1/4 = 0.25

    # Percentage indicators (RSI, DX): 0-100 range -> 0-1
    PERCENT_SCALE: float = 0.01

    # CCI: typically -200 to +200 -> -1 to +1
    CCI_SCALE: float = 1 / 200.0

    # Account state
    STOCK_SCALE: float = 2 ** -6       # 1/64
    CASH_SCALE: float = 2 ** -12       # 1/4096

    # ATR: typical range 0-10
    ATR_SCALE: float = 0.1

    # OBV: use signed log1p compression because cumulative volume can be huge.
    OBV_SCALE: float = 0.1

    # Gap (开盘缺口): tanh归一化后范围约[-0.1, 0.1]
    GAP_SCALE: float = 1.0  # Gap已经过tanh归一化，直接使用


@dataclass
class ColumnCategories:
    """
    Column categorization for scaling.

    Each category maps to a specific scaling factor.
    Add new indicator columns to the appropriate category.
    """
    # Price columns (both Chinese and English names)
    # Includes: OHLC, Bollinger Bands, SMAs
    PRICE_COLS: List[str] = field(default_factory=lambda: [
        # Basic OHLC
        '收盘', '开盘', '最高', '最低',
        'close', 'open', 'high', 'low',
        # Bollinger Bands
        'boll_ub', 'boll_lb', 'boll_mb',
        'bb_upper', 'bb_lower',
        # Simple Moving Averages
        'close_30_sma', 'close_60_sma', 'close_120_sma',
        'ma5', 'ma10', 'ma20',
        # Multi-timeframe BOLL + SMA (price-range indicators)
        'weekly_boll_ub', 'weekly_boll_lb', 'weekly_boll_mb',
        'weekly_ma10', 'weekly_ma20',
        'monthly_boll_ub', 'monthly_boll_lb', 'monthly_boll_mb',
        'monthly_ma10', 'monthly_ma20',
    ])

    # Volume columns
    VOLUME_COLS: List[str] = field(default_factory=lambda: [
        '成交量', 'volume'
    ])

    # Amount columns (成交额)
    AMOUNT_COLS: List[str] = field(default_factory=lambda: [
        '成交额', 'amount'
    ])

    # MACD-related columns
    MACD_COLS: List[str] = field(default_factory=lambda: [
        'macd', 'macd_signal', 'macd_hist',
        # Multi-timeframe MACD
        'weekly_macd', 'weekly_macd_signal', 'weekly_macd_hist',
        'monthly_macd', 'monthly_macd_signal', 'monthly_macd_hist',
    ])

    # Percentage-based indicators (0-100 range)
    PERCENT_COLS: List[str] = field(default_factory=lambda: [
        'rsi_30', 'rsi_14', 'rsi', 'mfi', 'dx_30', 'wr',
        # Multi-timeframe RSI
        'weekly_rsi_30', 'weekly_rsi_14',
        'monthly_rsi_30', 'monthly_rsi_14',
    ])

    # CCI columns (-200 to +200 range)
    CCI_COLS: List[str] = field(default_factory=lambda: [
        'cci_30'
    ])

    # ATR columns (0-10 typical range)
    ATR_COLS: List[str] = field(default_factory=lambda: [
        'atr'
    ])

    # KDJ columns (0-100 range)
    KDJ_COLS: List[str] = field(default_factory=lambda: [
        'kdj_k', 'kdj_d', 'kdj_j',
        # Multi-timeframe KDJ (weekly only, monthly too noisy)
        'weekly_kdj_k', 'weekly_kdj_d', 'weekly_kdj_j',
    ])

    # OBV columns (large cumulative values)
    OBV_COLS: List[str] = field(default_factory=lambda: [
        'obv'
    ])


class StateNormalizer:
    """
    Unified state normalization for training, backtesting, and prediction.

    Usage:
        normalizer = StateNormalizer()
        normalized_df = normalizer.normalize(df)

        # Or with account features
        state = normalizer.normalize_with_account(df, stock_owned, balance)

        # For stocks with negative prices (after forward adjustment):
        normalizer.set_price_offset(5.0)  # Offset to make prices positive
        normalized_df = normalizer.normalize(df)
    """

    def __init__(self,
                 scaling_config: Optional[ScalingConfig] = None,
                 column_categories: Optional[ColumnCategories] = None,
                 price_offset: float = 0.0):
        """
        Initialize the normalizer with optional custom configurations.

        Args:
            scaling_config: Custom scaling constants (default: ScalingConfig())
            column_categories: Custom column categories (default: ColumnCategories())
            price_offset: Offset to add to price columns before scaling (default: 0.0)
                         Used for stocks with negative prices after forward adjustment.
        """
        self.scaling = scaling_config or ScalingConfig()
        self.columns = column_categories or ColumnCategories()
        self.price_offset = price_offset

    def set_price_offset(self, offset: float):
        """
        Set the price offset for normalizing stocks with negative prices.

        After forward adjustment (前复权), some stocks may have negative
        historical prices. This offset is added to all price columns
        before scaling to ensure non-negative normalized values.

        Args:
            offset: Offset value to add to price columns (should be >= 0)
        """
        self.price_offset = offset

    def get_column_scale(self, col_name: str) -> float:
        """
        Get the scaling factor for a specific column.

        Args:
            col_name: Column name

        Returns:
            Scaling factor (1.0 if column not in any category)
        """
        if col_name in self.columns.PRICE_COLS:
            return self.scaling.PRICE_SCALE
        elif col_name in self.columns.VOLUME_COLS:
            return self.scaling.VOLUME_SCALE
        elif col_name in self.columns.AMOUNT_COLS:
            return self.scaling.AMOUNT_SCALE
        elif col_name in self.columns.MACD_COLS:
            return self.scaling.MACD_SCALE
        elif col_name in self.columns.PERCENT_COLS:
            return self.scaling.PERCENT_SCALE
        elif col_name in self.columns.CCI_COLS:
            return self.scaling.CCI_SCALE
        elif col_name in self.columns.ATR_COLS:
            return self.scaling.ATR_SCALE
        elif col_name in self.columns.OBV_COLS:
            return self.scaling.OBV_SCALE
        elif col_name in self.columns.KDJ_COLS:
            return self.scaling.PERCENT_SCALE  # KDJ uses same scale as other 0-100 indicators
        else:
            # Unknown columns: no scaling (return 1.0)
            return 1.0

    @staticmethod
    def _signed_log1p_scale(values: pd.Series, scale: float) -> pd.Series:
        numeric = pd.to_numeric(values, errors="coerce").fillna(0.0)
        return np.sign(numeric) * np.log1p(np.abs(numeric)) * scale

    def normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize a DataFrame using the configured scaling.

        For price columns, if price_offset is set (> 0), the offset is added
        before scaling to handle negative prices from forward adjustment.

        Args:
            df: Input DataFrame with feature columns

        Returns:
            Normalized DataFrame (copy)
        """
        result = df.copy()

        for col in result.columns:
            scale = self.get_column_scale(col)
            if col in self.columns.PRICE_COLS and self.price_offset > 0:
                # Apply offset to price columns before scaling
                result[col] = (result[col] + self.price_offset) * scale
            elif col in self.columns.VOLUME_COLS:
                result[col] = self._signed_log1p_scale(result[col], self.scaling.VOLUME_SCALE)
            elif col in self.columns.AMOUNT_COLS:
                result[col] = self._signed_log1p_scale(result[col], self.scaling.AMOUNT_SCALE)
            elif col in self.columns.OBV_COLS:
                result[col] = self._signed_log1p_scale(result[col], self.scaling.OBV_SCALE)
            elif scale != 1.0:
                result[col] = result[col] * scale

        return result

    def normalize_array(self, df: pd.DataFrame) -> np.ndarray:
        """
        Normalize DataFrame and return as numpy array.

        Args:
            df: Input DataFrame

        Returns:
            Normalized numpy array
        """
        return self.normalize(df).to_numpy(dtype=np.float32)

    def normalize_with_account(self,
                               df: pd.DataFrame,
                               stock_owned: int,
                               balance: float,
                               gap: Optional[float] = None,
                               avg_cost_price: float = 0.0,
                               current_price: float = 0.0,
                               asset: float = 0.0) -> np.ndarray:
        """
        Normalize DataFrame and append account state features and gap feature.

        This is the primary method used by environments and backtesting.

        Args:
            df: Input DataFrame (seq_length rows)
            stock_owned: Current stock holdings
            balance: Current cash balance
            gap: Opening gap percentage (optional, default: None)

        Returns:
            Normalized numpy array with shape:
            - (seq_length, num_features + 6)  # 2 account + 1 gap + 3 position features
        """
        # Normalize features
        state_array = self.normalize_array(df)

        # Scale account features
        stock_scaled = stock_owned * self.scaling.STOCK_SCALE
        cash_scaled = balance * self.scaling.CASH_SCALE

        # Create account features array (same value for all rows in window)
        account_features = np.full(
            (state_array.shape[0], 2),
            [stock_scaled, cash_scaled],
            dtype=np.float32
        )

        # Append account features
        state_with_account = np.hstack([state_array, account_features])

        # Add gap feature as a stable column; use 0 when gap is disabled.
        gap_value = 0.0 if gap is None else gap
        gap_feature = np.full(
            (state_array.shape[0], 1),
            gap_value,
            dtype=np.float32
        )
        state_with_account = np.hstack([state_with_account, gap_feature])

        # 新增：持仓成本相关特征（3个）
        position_value = stock_owned * current_price
        position_ratio = min(max(position_value / max(asset, 1e-8), 0.0), 1.0) if asset > 0 else 0.0

        if avg_cost_price > 0 and current_price > 0:
            unrealized_pnl_pct = np.tanh((current_price / avg_cost_price - 1.0) * 5.0)  # tanh压缩到[-1,1]
        else:
            unrealized_pnl_pct = 0.0

        cash_ratio = min(max(balance / max(asset, 1e-8), 0.0), 1.0) if asset > 0 else 1.0

        position_features = np.full(
            (state_with_account.shape[0], 3),
            [position_ratio, unrealized_pnl_pct, cash_ratio],
            dtype=np.float32
        )
        state_with_account = np.hstack([state_with_account, position_features])

        return state_with_account

    def get_feature_info(self) -> Dict[str, any]:
        """
        Get information about the feature scaling configuration.

        Useful for debugging and documentation.

        Returns:
            Dictionary with scaling info
        """
        return {
            'scaling_constants': {
                'PRICE_SCALE': self.scaling.PRICE_SCALE,
                'VOLUME_SCALE': self.scaling.VOLUME_SCALE,
                'AMOUNT_SCALE': self.scaling.AMOUNT_SCALE,
                'MACD_SCALE': self.scaling.MACD_SCALE,
                'PERCENT_SCALE': self.scaling.PERCENT_SCALE,
                'CCI_SCALE': self.scaling.CCI_SCALE,
                'ATR_SCALE': self.scaling.ATR_SCALE,
                'OBV_SCALE': self.scaling.OBV_SCALE,
                'STOCK_SCALE': self.scaling.STOCK_SCALE,
                'CASH_SCALE': self.scaling.CASH_SCALE,
            },
            'column_categories': {
                'price': self.columns.PRICE_COLS,
                'volume': self.columns.VOLUME_COLS,
                'amount': self.columns.AMOUNT_COLS,
                'macd': self.columns.MACD_COLS,
                'percent': self.columns.PERCENT_COLS,
                'cci': self.columns.CCI_COLS,
                'atr': self.columns.ATR_COLS,
                'kdj': self.columns.KDJ_COLS,
                'obv': self.columns.OBV_COLS,
            }
        }


# Global singleton instance for convenience
_default_normalizer: Optional[StateNormalizer] = None


def get_state_normalizer() -> StateNormalizer:
    """
    Get the default StateNormalizer singleton.

    Returns:
        StateNormalizer instance
    """
    global _default_normalizer
    if _default_normalizer is None:
        _default_normalizer = StateNormalizer()
    return _default_normalizer


# Action space configuration
class ActionSpaceConfig:
    """
    Centralized action space configuration.

    Continuous action space: [-1, 1]
    - Positive values: Buy (percentage of available cash)
    - Negative values: Sell (percentage of holdings)
    - Near zero (within HOLD_THRESHOLD): Hold
    """

    # Dead zone threshold - actions within this range are treated as "hold"
    HOLD_THRESHOLD: float = 0.10

    # Ignore tiny same-direction deltas to reduce over-trading.
    MIN_EFFECTIVE_DELTA: float = 0.10

    # Require stronger magnitude when switching direction.
    MIN_REVERSAL_ACTION: float = 0.30

    # Transaction fee rate
    TRANSACTION_FEE: float = 0.001

    @classmethod
    def is_hold_action(cls, action: float) -> bool:
        """Check if action is in the hold zone."""
        return abs(action) < cls.HOLD_THRESHOLD

    @classmethod
    def is_buy_action(cls, action: float) -> bool:
        """Check if action is a buy."""
        return action >= cls.HOLD_THRESHOLD

    @classmethod
    def is_sell_action(cls, action: float) -> bool:
        """Check if action is a sell."""
        return action <= -cls.HOLD_THRESHOLD

    @classmethod
    def get_action_type(cls, action: float) -> str:
        """Get action type string."""
        if cls.is_hold_action(action):
            return "hold"
        elif cls.is_buy_action(action):
            return "buy"
        else:
            return "sell"


if __name__ == "__main__":
    # Test the normalizer
    normalizer = StateNormalizer()

    # Print feature info
    info = normalizer.get_feature_info()
    print("Scaling Constants:")
    for name, value in info['scaling_constants'].items():
        print(f"  {name}: {value}")

    print("\nColumn Categories:")
    for category, cols in info['column_categories'].items():
        print(f"  {category}: {cols}")

    # Test with sample data
    sample_df = pd.DataFrame({
        '收盘': [10.5, 10.6, 10.7],
        '成交量': [1000000, 1100000, 1200000],
        'macd': [0.05, 0.06, 0.04],
        'rsi_30': [55.0, 60.0, 58.0],
        'cci_30': [100.0, 120.0, 80.0],
    })

    print("\nOriginal Data:")
    print(sample_df)

    normalized = normalizer.normalize(sample_df)
    print("\nNormalized Data:")
    print(normalized)
