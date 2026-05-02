"""
Unit tests for continuous action anti-churn filters.
"""

import os
import sys

# Add backend directory to import path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core.state_space import ActionSpaceConfig
from envs.stock_day_env import SingleStockDayEnv


def _make_minimal_env(
    *,
    balance: float = 10000.0,
    stock_owned: int = 0,
    transaction_fee: float = 0.001,
    last_action: float = 0.0,
) -> SingleStockDayEnv:
    """Create a lightweight env instance without loading market data."""
    env = SingleStockDayEnv.__new__(SingleStockDayEnv)
    env.balance = balance
    env.stock_owned = stock_owned
    env.transaction_fee = transaction_fee
    env.recent_trades = []
    env._last_executed_continuous_action = last_action
    return env


def test_action_space_threshold_constants():
    assert ActionSpaceConfig.HOLD_THRESHOLD == 0.05
    assert ActionSpaceConfig.MIN_EFFECTIVE_DELTA == 0.10
    assert ActionSpaceConfig.MIN_REVERSAL_ACTION == 0.30


def test_filter_ignores_tiny_same_direction_delta():
    env = _make_minimal_env(last_action=0.60)
    filtered = env._filter_continuous_action(0.66)
    assert filtered == 0.0


def test_filter_allows_same_direction_meaningful_delta():
    env = _make_minimal_env(last_action=0.60)
    filtered = env._filter_continuous_action(0.71)
    assert filtered == 0.71


def test_filter_blocks_weak_reversal():
    env = _make_minimal_env(last_action=0.55)
    filtered = env._filter_continuous_action(-0.25)
    assert filtered == 0.0


def test_filter_allows_strong_reversal():
    env = _make_minimal_env(last_action=0.55)
    filtered = env._filter_continuous_action(-0.40)
    assert filtered == -0.40


def test_execute_continuous_dead_zone_holds():
    env = _make_minimal_env(balance=1000.0, stock_owned=10, last_action=0.0)
    punishment, trade_cost = env._execute_continuous_action(0.03, current_price=10.0)

    assert punishment == 0.0
    assert trade_cost == 0.0
    assert env.stock_owned == 10
    assert env.balance == 1000.0
    assert env._last_executed_continuous_action == 0.0


def test_execute_continuous_suppresses_small_same_direction_adjustment():
    env = _make_minimal_env(balance=1000.0, stock_owned=0, last_action=0.0)
    env._execute_continuous_action(0.60, current_price=10.0)
    first_stock = env.stock_owned
    first_balance = env.balance

    # Same direction with tiny delta (< 0.10) should be filtered to hold.
    punishment, trade_cost = env._execute_continuous_action(0.65, current_price=10.0)

    assert punishment == 0.0
    assert trade_cost == 0.0
    assert env.stock_owned == first_stock
    assert env.balance == first_balance
    assert env._last_executed_continuous_action == 0.60


def test_execute_continuous_requires_strong_reversal_before_flipping():
    env = _make_minimal_env(balance=0.0, stock_owned=100, last_action=0.60)

    # Weak reversal is blocked.
    punishment1, trade_cost1 = env._execute_continuous_action(-0.20, current_price=10.0)
    assert punishment1 == 0.0
    assert trade_cost1 == 0.0
    assert env.stock_owned == 100
    assert env._last_executed_continuous_action == 0.60

    # Strong reversal executes sell.
    punishment2, trade_cost2 = env._execute_continuous_action(-0.40, current_price=10.0)
    assert punishment2 == 0.0
    assert trade_cost2 > 0.0
    assert env.stock_owned < 100
    assert env._last_executed_continuous_action == -0.40
