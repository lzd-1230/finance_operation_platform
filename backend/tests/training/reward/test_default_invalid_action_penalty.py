"""Tests for default-mode auxiliary invalid action penalty."""

import math

import pytest

from core.config import SystemConfig
from envs.stock_day_env import SingleStockDayEnv


def _make_env():
    cfg = SystemConfig()
    env = SingleStockDayEnv.__new__(SingleStockDayEnv)
    env.reward_config = cfg.reward
    return env


def test_default_invalid_penalty_is_small_and_capped():
    env = _make_env()

    weak = env._compute_default_invalid_action_penalty(0.2)
    strong = env._compute_default_invalid_action_penalty(1.0)

    assert 0 < weak < strong
    assert strong == pytest.approx(env.reward_config.default_invalid_action_cap)
    assert strong <= 0.05


def test_default_invalid_penalty_scales_with_action_magnitude():
    env = _make_env()

    small = env._compute_default_invalid_action_penalty(0.1)
    medium = env._compute_default_invalid_action_penalty(0.5)

    assert small < medium < env.reward_config.default_invalid_action_cap


def test_repeated_flat_trade_noop_penalty_offsets_down_market_empty_sell_alpha():
    env = _make_env()
    env._flat_inaction_steps = 60

    rc = env.reward_config
    benchmark_exposure = rc.default_alpha_benchmark_exposure
    one_percent_down_empty_alpha = rc.default_weight_differential * (
        rc.default_diff_scale
        * math.tanh(benchmark_exposure / rc.default_diff_scale)
    )
    # Avoid making this test depend on tanh internals; it documents the
    # collapse threshold: a repeated empty SELL must cost more than the
    # approximate reward from sitting in cash while the benchmark is down.
    repeated_empty_sell_penalty = (
        env._compute_default_invalid_action_penalty(-1.0)
        + env._compute_default_flat_trade_noop_penalty(-1.0)
    )

    assert repeated_empty_sell_penalty > one_percent_down_empty_alpha
