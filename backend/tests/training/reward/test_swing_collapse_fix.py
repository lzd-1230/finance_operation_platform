"""Tests for swing reward invalid action penalty restoration.

Phase 1 fix: _execute_continuous_action must penalize invalid sells
(no holdings) and invalid buys (no cash) with a gradient proportional
to action magnitude, using RewardConfig parameters.
"""

import pytest

from core.config import RewardConfig


def _make_env(stock_owned, balance, price, reward_mode="swing"):
    """Create a minimal SingleStockDayEnv for testing _execute_continuous_action."""
    from envs.stock_day_env import SingleStockDayEnv
    from core.config import SystemConfig

    cfg = SystemConfig()
    cfg.reward.reward_mode = reward_mode
    env = SingleStockDayEnv.__new__(SingleStockDayEnv)
    env.reward_config = cfg.reward
    env.stock_owned = stock_owned
    env.balance = balance
    env.transaction_fee = 0.001
    env._last_executed_continuous_action = 0.0
    env.recent_trades = []
    env._filter_continuous_action = lambda a: a
    return env


# ---- Invalid sell ----

class TestInvalidSellPenalty:
    """When stock_owned == 0, any sell action must produce a negative punishment."""

    def test_invalid_sell_penalizes(self):
        env = _make_env(stock_owned=0, balance=100000.0, price=10.0)
        punishment, _ = env._execute_continuous_action(-1.0, 10.0)
        assert punishment < 0, f"Expected negative punishment, got {punishment}"

    def test_invalid_sell_gradient(self):
        env_a = _make_env(stock_owned=0, balance=100000.0, price=10.0)
        env_b = _make_env(stock_owned=0, balance=100000.0, price=10.0)
        p_a, _ = env_a._execute_continuous_action(-1.0, 10.0)
        p_b, _ = env_b._execute_continuous_action(-0.3, 10.0)
        assert p_a < p_b < 0, f"Expected p_a < p_b < 0, got p_a={p_a}, p_b={p_b}"

    def test_invalid_sell_scale_respected(self):
        scale = 0.5
        env = _make_env(stock_owned=0, balance=100000.0, price=10.0)
        env.reward_config.swing_invalid_sell_scale = scale
        punishment, _ = env._execute_continuous_action(-1.0, 10.0)
        expected = -scale * 1.0
        assert abs(punishment - expected) < 1e-9, f"Expected {expected}, got {punishment}"


# ---- Invalid buy ----

class TestInvalidBuyPenalty:
    """When balance == 0, any buy action must produce a negative punishment."""

    def test_invalid_buy_penalizes(self):
        env = _make_env(stock_owned=100, balance=0.0, price=10.0)
        punishment, _ = env._execute_continuous_action(0.8, 10.0)
        assert punishment < 0, f"Expected negative punishment, got {punishment}"

    def test_invalid_buy_gradient(self):
        env_a = _make_env(stock_owned=100, balance=0.0, price=10.0)
        env_b = _make_env(stock_owned=100, balance=0.0, price=10.0)
        p_a, _ = env_a._execute_continuous_action(1.0, 10.0)
        p_b, _ = env_b._execute_continuous_action(0.3, 10.0)
        assert p_a < p_b < 0, f"Expected p_a < p_b < 0, got p_a={p_a}, p_b={p_b}"

    def test_invalid_buy_scale_respected(self):
        scale = 0.5
        env = _make_env(stock_owned=100, balance=0.0, price=10.0)
        env.reward_config.swing_invalid_buy_scale = scale
        punishment, _ = env._execute_continuous_action(1.0, 10.0)
        expected = -scale * 1.0
        assert abs(punishment - expected) < 1e-9, f"Expected {expected}, got {punishment}"


# ---- Valid trades: no invalid-action penalty ----

class TestValidTradeNoPenalty:
    """Normal buys/sells should not trigger the invalid-action penalty."""

    def test_valid_buy_no_invalid_penalty(self):
        env = _make_env(stock_owned=0, balance=100000.0, price=10.0)
        punishment, trade_cost = env._execute_continuous_action(0.5, 10.0)
        assert trade_cost > 0
        assert punishment == 0.0

    def test_valid_sell_no_invalid_penalty(self):
        env = _make_env(stock_owned=1000, balance=100.0, price=10.0)
        punishment, trade_cost = env._execute_continuous_action(-0.5, 10.0)
        assert trade_cost > 0
        assert punishment == 0.0

    def test_hold_no_penalty(self):
        env = _make_env(stock_owned=0, balance=0.0, price=10.0)
        punishment, _ = env._execute_continuous_action(0.01, 10.0)
        assert punishment == 0.0
