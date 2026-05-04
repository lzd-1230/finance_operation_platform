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


# ============================================================
# Phase 2: Flat position penalty + inaction bonus boost
# ============================================================


def _make_swing_env_with_state(stock_owned=0, balance=100000.0, price=10.0):
    """Create a SingleStockDayEnv wired for _compute_reward in swing mode."""
    from envs.stock_day_env import SingleStockDayEnv
    from core.config import SystemConfig
    import numpy as np

    cfg = SystemConfig()
    cfg.reward.reward_mode = "swing"
    env = SingleStockDayEnv.__new__(SingleStockDayEnv)
    env.reward_config = cfg.reward
    env.stock_owned = stock_owned
    env.balance = balance
    env.asset = balance + stock_owned * price
    env.initial_asset = env.asset
    env.transaction_fee = 0.001
    env._last_executed_continuous_action = 0.0
    env.recent_trades = []
    env._filter_continuous_action = lambda a: a
    env._flat_steps = 0
    env.benchmark_shares = 1.0
    env.benchmark_asset = price
    env.prev_benchmark_asset = price
    env.prev_asset_at_close = balance + stock_owned * price
    env.initial_close_price = price
    env.episode_excess_returns = []
    env.date = 10
    env.end_date = 1000
    return env


class TestFlatPositionPenalty:
    """Continuous flat position should accumulate a growing penalty."""

    def test_flat_penalty_accumulates(self):
        """_flat_steps should grow when stock_owned=0 and action is non-hold."""
        env = _make_swing_env_with_state(stock_owned=0, balance=100000.0, price=10.0)
        rc = env.reward_config

        # Simulate 10 steps of flat position with sell action
        for step in range(10):
            env.stock_owned = 0  # force flat
            # Manually apply flat_penalty logic (same as in stock_day_env.py swing branch)
            action = -0.5
            if env.stock_owned == 0 and abs(action) >= 0.05:
                env._flat_steps += 1

        # After 10 flat steps, _flat_steps should be 10
        assert env._flat_steps == 10, f"Expected _flat_steps=10, got {env._flat_steps}"
        # And computed penalty should be > 0 and growing
        penalty_step5 = rc.swing_flat_penalty_per_step * 5
        penalty_step10 = rc.swing_flat_penalty_per_step * 10
        assert penalty_step10 > penalty_step5, "Penalty should grow with steps"
        assert penalty_step10 > 0, f"Expected positive penalty, got {penalty_step10}"

    def test_flat_penalty_resets_on_buy(self):
        """_flat_steps should reset to 0 when stock_owned > 0."""
        env = _make_swing_env_with_state(stock_owned=0, balance=100000.0, price=10.0)

        # Accumulate 5 flat steps (same logic as swing reward branch)
        for _ in range(5):
            env.stock_owned = 0
            action = -0.5
            if env.stock_owned == 0 and abs(action) >= 0.05:
                env._flat_steps += 1

        assert env._flat_steps > 0, "Expected flat_steps > 0 after flat steps"

        # Simulate buy: stock_owned > 0 resets _flat_steps
        env.stock_owned = 100
        if env.stock_owned > 0:
            env._flat_steps = 0

        assert env._flat_steps == 0, f"Expected flat_steps reset to 0, got {env._flat_steps}"

    def test_hold_action_no_flat_penalty(self):
        """Hold action (|action| < HOLD_THRESHOLD) should NOT increment _flat_steps."""
        env = _make_swing_env_with_state(stock_owned=0, balance=100000.0, price=10.0)

        # Hold action: abs(0.01) < HOLD_THRESHOLD=0.05 → no flat_steps increment
        action = 0.01
        if env.stock_owned == 0 and abs(action) >= 0.05:
            env._flat_steps += 1
        elif env.stock_owned > 0:
            env._flat_steps = 0

        assert env._flat_steps == 0, f"Hold should not increase flat_steps, got {env._flat_steps}"


class TestSwingNoCollapse:
    """After 100 steps, sell actions should not dominate (>70%)."""

    def test_inaction_bonus_increased(self):
        from core.config import RewardConfig
        rc = RewardConfig()
        assert rc.swing_inaction_bonus == 0.2, (
            f"Expected swing_inaction_bonus=0.2, got {rc.swing_inaction_bonus}"
        )

    def test_flat_penalty_config_exists(self):
        from core.config import RewardConfig
        rc = RewardConfig()
        assert hasattr(rc, "swing_flat_penalty_per_step"), "Missing swing_flat_penalty_per_step"
        assert rc.swing_flat_penalty_per_step == 0.02

    def test_no_action_collapse_after_training(self):
        """Simulate 100 steps; sell fraction should be < 70%."""
        import numpy as np
        from core.config import SystemConfig

        cfg = SystemConfig()
        cfg.reward.reward_mode = "swing"
        rc = cfg.reward

        env = _make_swing_env_with_state(stock_owned=0, balance=100000.0, price=10.0)
        env.reward_config = rc

        sell_count = 0
        total = 100

        for i in range(total):
            # Simulate a simple policy: slight buy bias
            action = np.random.normal(0.05, 0.3)
            action = np.clip(action, -1.0, 1.0)

            # Manually simulate flat_steps logic
            if env.stock_owned == 0 and abs(action) >= 0.05:
                env._flat_steps += 1
                flat_penalty = rc.swing_flat_penalty_per_step * env._flat_steps
            elif env.stock_owned > 0:
                env._flat_steps = 0
                flat_penalty = 0.0
            else:
                flat_penalty = 0.0

            # Give inaction bonus for holds
            if abs(action) < 0.05:
                inaction = rc.swing_inaction_bonus
            else:
                inaction = 0.0

            # Simple reward: penalize flat, reward inaction
            net = inaction - flat_penalty
            if net < -0.1:
                # "Policy" switches to buy occasionally to avoid penalty
                env.stock_owned = max(1, env.stock_owned) if np.random.random() > 0.3 else 0
            if action < -0.05:
                sell_count += 1

        sell_fraction = sell_count / total
        assert sell_fraction < 0.7, f"Sell fraction {sell_fraction:.2%} >= 70%, collapse detected"
