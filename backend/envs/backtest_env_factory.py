"""
Backtest Environment Factory.

Creates SingleStockDayEnv instances for backtesting, ensuring consistent
data loading and state construction with training.

Usage:
    env = create_backtest_env(
        stock_code="600019",
        seq_length=10,
        initial_balance=100000,
        dataset="raw",
        start_date="2023-01-01",
        end_date="2023-12-31",
    )
"""

import os
import sys
from typing import Optional, Tuple, List
from datetime import datetime

import numpy as np
import pandas as pd

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.config import SystemConfig, EnvConfig, PathConfig
from envs.stock_day_env import SingleStockDayEnv


def create_backtest_env(
    stock_code: str,
    seq_length: int,
    initial_balance: float,
    initial_stock_owned: int = 0,
    dataset: str = "raw",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    transaction_fee: float = 0.001,
    stock_data_path: Optional[str] = None,
) -> SingleStockDayEnv:
    """
    Create a SingleStockDayEnv instance for backtesting.

    This factory function ensures that backtesting uses exactly the same
    data loading and state construction logic as training.

    Args:
        stock_code: Stock code (e.g., "600019")
        seq_length: Sequence length for state
        initial_balance: Initial account balance
        initial_stock_owned: Initial stock holdings
        dataset: Dataset type ("raw", "train", or "test")
        start_date: Start date in "YYYY-MM-DD" format (optional)
        end_date: End date in "YYYY-MM-DD" format (optional)
        transaction_fee: Transaction fee rate
        stock_data_path: Path to stock data directory (auto-detected if None)

    Returns:
        Configured SingleStockDayEnv instance with backtest range set

    Example:
        ```python
        # Create environment for full dataset
        env = create_backtest_env("600019", seq_length=10, initial_balance=100000)

        # Create environment for date range
        env = create_backtest_env(
            "600019", seq_length=10, initial_balance=100000,
            start_date="2023-01-01", end_date="2023-06-30"
        )
        ```
    """
    # Determine stock data path
    if stock_data_path is None:
        # Default path relative to project root - use absolute path with forward slashes
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        # Convert to forward slashes for Windows compatibility
        stock_data_path = project_root.replace(os.sep, '/') + "/backend/database/stockData"

    print(f"[BacktestEnv] stock_data_path: {stock_data_path}")
    print(f"[BacktestEnv] stock_code: {stock_code}")
    print(f"[BacktestEnv] file exists: {os.path.exists(stock_data_path)}")

    # Create path config
    path_config = PathConfig(stock_data_path=stock_data_path)

    # Create env config for single stock
    env_config = EnvConfig(
        stock_list=[(stock_code, dataset)],
        seq_length=seq_length,
        initial_balance=initial_balance,
        initial_stock_owned=initial_stock_owned,
        transaction_fee=transaction_fee,
        random_init=False,  # Backtest uses deterministic initialization
    )

    # Create system config
    config = SystemConfig(
        env=env_config,
        paths=path_config,
        train_mode=False,  # Not training mode
    )

    # Create environment
    env = SingleStockDayEnv(config)

    # Handle date range if specified
    if start_date and end_date:
        start_idx, end_idx = _date_range_to_indices(
            env.dates, start_date, end_date, seq_length
        )

        if start_idx >= end_idx:
            raise ValueError(
                f"Invalid date range: start_idx={start_idx} >= end_idx={end_idx}. "
                f"Dates: {start_date} to {end_date}"
            )

        # Set backtest range
        env.set_backtest_range(start_idx, end_idx)

        print(f"[BacktestEnv] Set backtest range: {start_idx} to {end_idx}")
        print(f"[BacktestEnv] Dates: {start_date} to {end_date}")
    else:
        # Use full available range
        min_start = seq_length
        max_end = len(env.df) - 1
        env.set_backtest_range(min_start, max_end)
        print(f"[BacktestEnv] Using full range: {min_start} to {max_end}")

    return env


def _date_to_index(dates: List[str], target_date: str) -> int:
    """Convert date string to index in dates list."""
    target = datetime.strptime(target_date, "%Y-%m-%d")

    for i, date_str in enumerate(dates):
        try:
            date = datetime.strptime(date_str, "%Y-%m-%d")
            if date >= target:
                return i
        except (ValueError, TypeError):
            # Handle invalid date format
            continue

    # Return last index if target date is after all dates
    return len(dates) - 1


def _date_range_to_indices(
    dates: List[str],
    start_date: str,
    end_date: str,
    seq_length: int,
) -> Tuple[int, int]:
    """
    Convert date range to indices.

    Args:
        dates: List of date strings
        start_date: Start date in "YYYY-MM-DD" format
        end_date: End date in "YYYY-MM-DD" format
        seq_length: Sequence length (start_idx will be adjusted to account for this)

    Returns:
        Tuple of (start_idx, end_idx)
    """
    start_idx = _date_to_index(dates, start_date)
    end_idx = _date_to_index(dates, end_date)

    # Ensure we have enough history data
    # start_idx must be at least seq_length to have sufficient history
    start_idx = max(start_idx, seq_length)

    # end_idx should be valid
    end_idx = min(end_idx, len(dates) - 1)

    return start_idx, end_idx


def create_env_for_range(
    env: SingleStockDayEnv,
    start_idx: int,
    end_idx: int,
) -> SingleStockDayEnv:
    """
    Configure an existing environment for a specific date range.

    Useful when you already have an environment instance and want to
    run backtesting on a subset of dates.

    Args:
        env: Existing SingleStockDayEnv instance
        start_idx: Start index (will be adjusted to account for seq_length)
        end_idx: End index

    Returns:
        The same environment with backtest range configured
    """
    # Ensure start_idx accounts for seq_length
    start_idx = max(start_idx, env.seq_length)

    if start_idx >= end_idx:
        raise ValueError(f"Invalid range: {start_idx} >= {end_idx}")

    env.set_backtest_range(start_idx, end_idx)
    return env


def get_backtest_data_info(env: SingleStockDayEnv) -> dict:
    """
    Get information about the backtest data range.

    Args:
        env: SingleStockDayEnv instance (should have backtest_mode set)

    Returns:
        Dictionary with data range information
    """
    if not hasattr(env, 'backtest_mode') or not env.backtest_mode:
        return {
            'error': 'Environment not configured for backtest',
            'available_rows': len(env.df),
            'dates_range': f"{env.dates[0]} to {env.dates[-1]}" if env.dates else "N/A"
        }

    return {
        'stock_code': env.current_stock_code,
        'dataset': env.current_dataset,
        'start_idx': env.backtest_start,
        'end_idx': env.backtest_end,
        'total_steps': env.backtest_end - env.backtest_start + 1,
        'start_date': env.dates[env.backtest_start] if env.backtest_start < len(env.dates) else "N/A",
        'end_date': env.dates[env.backtest_end] if env.backtest_end < len(env.dates) else "N/A",
        'seq_length': env.seq_length,
        'initial_balance': env.initial_balance,
        'total_rows': len(env.df),
        'available_dates': f"{env.dates[0]} to {env.dates[-1]}" if env.dates else "N/A"
    }
