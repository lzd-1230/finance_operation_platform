"""
Price Offset Cache Manager.

This module provides a singleton cache for storing price offsets for stocks
with negative prices after forward adjustment (前复权/qfq).

The cache is stored in memory only (no file persistence) since:
- Stock count is limited (a few to dozens)
- Offset calculation is fast (single DataFrame traversal)
- Simplicity and reliability are preferred over persistence
"""

from typing import Dict, Optional


class PriceOffsetCache:
    """
    Price offset cache manager (Singleton pattern).

    Stores and retrieves price offsets for stocks that have negative prices
    after forward adjustment. The offset ensures all prices are >= 0 for
    proper normalization.

    Note: Cache is in-memory only. Offsets are recalculated on process restart.

    Usage:
        cache = get_price_offset_cache()

        # Check if offset exists
        if cache.has("600019"):
            offset = cache.get("600019")
        else:
            offset = calculate_offset(...)
            cache.set("600019", offset)
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._cache: Dict[str, float] = {}
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        # Only initialize once
        if not self._initialized:
            self._initialized = True

    def get(self, stock_code: str) -> Optional[float]:
        """
        Get the price offset for a stock.

        Args:
            stock_code: Stock code (e.g., "600019")

        Returns:
            Price offset value, or None if not cached
        """
        return self._cache.get(stock_code)

    def set(self, stock_code: str, offset: float):
        """
        Set the price offset for a stock.

        Args:
            stock_code: Stock code (e.g., "600019")
            offset: Price offset value (should be >= 0)
        """
        self._cache[stock_code] = offset

    def has(self, stock_code: str) -> bool:
        """
        Check if a stock has a cached offset.

        Args:
            stock_code: Stock code

        Returns:
            True if offset is cached
        """
        return stock_code in self._cache

    def clear(self, stock_code: str = None):
        """
        Clear cache entries.

        Args:
            stock_code: If provided, clear only this stock's entry.
                       If None, clear all entries.
        """
        if stock_code:
            if stock_code in self._cache:
                del self._cache[stock_code]
        else:
            self._cache = {}

    def get_all(self) -> Dict[str, float]:
        """
        Get all cached offsets.

        Returns:
            Dictionary of stock_code -> offset
        """
        return self._cache.copy()


def get_price_offset_cache() -> PriceOffsetCache:
    """
    Get the singleton PriceOffsetCache instance.

    Returns:
        PriceOffsetCache instance
    """
    return PriceOffsetCache()


def calculate_price_offset(df, price_cols: list = None) -> float:
    """
    Calculate the price offset needed to make all price columns non-negative.

    Args:
        df: DataFrame with stock data
        price_cols: List of price column names to check. If None, uses default list.

    Returns:
        Offset value (>= 0). If all prices are non-negative, returns 0.0.
    """
    import pandas as pd

    if price_cols is None:
        # Default price columns (both Chinese and English names)
        price_cols = [
            '收盘', '开盘', '最高', '最低',
            'close', 'open', 'high', 'low',
            'boll_ub', 'boll_lb', 'boll_mb',
            'close_30_sma', 'close_60_sma'
        ]

    min_price = float('inf')

    for col in price_cols:
        if col in df.columns:
            col_min = df[col].min()
            if pd.notna(col_min) and col_min < min_price:
                min_price = col_min

    if min_price < 0:
        # Add small epsilon to ensure strictly positive
        return abs(min_price) + 0.01

    return 0.0


if __name__ == "__main__":
    # Test the cache
    cache = get_price_offset_cache()

    print("Testing PriceOffsetCache...")

    # Test set/get
    cache.set("TEST001", 5.5)
    assert cache.get("TEST001") == 5.5
    assert cache.has("TEST001") == True
    assert cache.has("NONEXIST") == False

    # Test clear single
    cache.clear("TEST001")
    assert cache.has("TEST001") == False

    # Test clear all
    cache.set("TEST002", 1.0)
    cache.set("TEST003", 2.0)
    cache.clear()
    assert len(cache.get_all()) == 0

    print("All tests passed!")
