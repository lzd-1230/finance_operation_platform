import numpy as np
import pandas as pd
import pytest

from core.config import SystemConfig
from envs.stock_day_env import SingleStockDayEnv


def _build_env(
    monkeypatch,
    closes,
    price_offset=0.0,
    initial_balance=100.0,
    initial_stock_owned=10,
    reward_basis="initial_asset",
):
    opens = list(closes)
    highs = [c + 0.5 for c in closes]
    lows = [c - 0.5 for c in closes]
    volumes = [1000.0] * len(closes)
    dates = [f"2024-01-{i+1:02d}" for i in range(len(closes))]

    df = pd.DataFrame(
        {
            "close": closes,
            "open": opens,
            "high": highs,
            "low": lows,
            "volume": volumes,
        }
    )

    def _mock_preload_all_stocks(self):
        self.stock_data_cache = {
            "600019": {
                "df": df.copy(),
                "dates": dates,
                "dataset": "train",
                "columns": list(df.columns),
                "price_offset": price_offset,
            }
        }

    monkeypatch.setattr(SingleStockDayEnv, "_preload_all_stocks", _mock_preload_all_stocks)

    config = SystemConfig()
    config.train_mode = True
    config.env.stock_list = [("600019", "train")]
    config.env.seq_length = 2
    config.env.initial_balance = initial_balance
    config.env.initial_stock_owned = initial_stock_owned
    config.env.random_init = False
    config.env.reward_denominator_basis = reward_basis

    env = SingleStockDayEnv(config)
    env.reset()
    return env


def test_excess_pct_uses_initial_asset_denominator(monkeypatch):
    env = _build_env(
        monkeypatch,
        closes=[10.0, 20.0, 13.0, 13.0],
        initial_balance=100.0,
        initial_stock_owned=10,
        reward_basis="initial_asset",
    )

    _, _, _, _, info = env.step(0.0)
    components = info["reward_components"]

    expected_initial_asset = 100.0 + 10 * 20.0  # reset uses date=2 -> date-1 close=20
    expected_asset = 100.0 + 10 * 13.0
    expected_benchmark_prev = expected_initial_asset
    expected_benchmark_curr = (expected_initial_asset / 20.0) * 13.0
    expected_excess_asset = (
        expected_asset - expected_initial_asset
        - (expected_benchmark_curr - expected_benchmark_prev)
    )
    expected_excess_pct = expected_excess_asset / expected_initial_asset * 100.0

    assert env.reward_denominator_basis == "initial_asset"
    assert env.reward_denominator == pytest.approx(expected_initial_asset)
    assert components["excess_pct"] == pytest.approx(expected_excess_pct, rel=1e-6)


def test_terminal_reward_uses_initial_asset_denominator(monkeypatch):
    env = _build_env(
        monkeypatch,
        closes=[10.0, 20.0, 13.0, 13.0],
        initial_balance=100.0,
        initial_stock_owned=10,
        reward_basis="initial_asset",
    )

    _, _, terminated, _, info = env.step(0.0)
    assert terminated is True  # len=4, seq=2 => first step already terminal

    expected_initial_asset = 100.0 + 10 * 20.0
    expected_asset = 100.0 + 10 * 13.0
    expected_return_pct = (expected_asset - expected_initial_asset) / expected_initial_asset * 100.0
    expected_terminal_reward = 30.0 * np.tanh(expected_return_pct / 30.0)

    assert info["reward_components"]["terminal_reward"] == pytest.approx(expected_terminal_reward, rel=1e-6)
    assert info["reward_components"]["terminal_reward"] < 0


def test_drawdown_penalty_basis_switch(monkeypatch):
    env_asset_basis = _build_env(
        monkeypatch,
        closes=[10.0, 20.0, 13.0, 13.0],
        initial_balance=100.0,
        initial_stock_owned=10,
        reward_basis="initial_asset",
    )
    _, _, _, _, info_asset_basis = env_asset_basis.step(0.0)

    env_balance_basis = _build_env(
        monkeypatch,
        closes=[10.0, 20.0, 13.0, 13.0],
        initial_balance=100.0,
        initial_stock_owned=10,
        reward_basis="initial_balance",
    )
    _, _, _, _, info_balance_basis = env_balance_basis.step(0.0)

    # Under initial_asset basis: threshold is 0.8 * 300 = 240, asset=230 -> penalty triggered
    assert info_asset_basis["reward_components"]["drawdown_penalty"] < 0
    # Under initial_balance basis: threshold is 0.8 * 100 = 80, asset=230 -> no penalty
    assert info_balance_basis["reward_components"]["drawdown_penalty"] == pytest.approx(0.0)


def test_price_offset_reward_matches_equivalent_positive_prices(monkeypatch):
    env_offset = _build_env(
        monkeypatch,
        closes=[-40.0, -30.0, -35.0, -34.0],
        price_offset=50.0,
        initial_balance=100.0,
        initial_stock_owned=10,
        reward_basis="initial_asset",
    )
    _, reward_offset, _, _, info_offset = env_offset.step(0.0)

    env_positive = _build_env(
        monkeypatch,
        closes=[10.0, 20.0, 15.0, 16.0],  # equivalent effective closes after +50 offset
        price_offset=0.0,
        initial_balance=100.0,
        initial_stock_owned=10,
        reward_basis="initial_asset",
    )
    _, reward_positive, _, _, info_positive = env_positive.step(0.0)

    assert info_offset["close_price"] == pytest.approx(info_positive["close_price"])
    assert reward_offset == pytest.approx(reward_positive, rel=1e-6)
    assert info_offset["reward_components"]["annualized_return"] == pytest.approx(
        info_positive["reward_components"]["annualized_return"], rel=1e-6
    )
