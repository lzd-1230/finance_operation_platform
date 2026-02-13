import asyncio
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from api.routes import backtest as backtest_module


class _FakeEnv:
    def __init__(self):
        self.current_stock_code = "FAKE"
        self.dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
        self._close_offset = [12.8, 13.0, 13.2]
        self.initial_balance = 1000.0
        self.initial_stock_owned = 10
        self.balance = self.initial_balance
        self.stock_owned = self.initial_stock_owned
        self.asset = 0.0
        self.initial_asset = 0.0
        self.benchmark_shares = 0.0
        self.backtest_start = 1
        self.backtest_end = 2
        self.observation_space = SimpleNamespace(shape=(3, 4))
        self.date = 1

    def set_backtest_range(self, start_idx: int, end_idx: int):
        self.backtest_start = start_idx
        self.backtest_end = end_idx

    def set_policy_for_uncertainty(self, *_args, **_kwargs):
        return None

    def reset_for_backtest(self, index: int):
        self.date = index
        initial_price = self._close_offset[index - 1 if index > 0 else 0]
        self.balance = self.initial_balance
        self.stock_owned = self.initial_stock_owned
        self.initial_asset = self.balance + self.stock_owned * initial_price
        self.asset = self.initial_asset
        self.benchmark_shares = self.initial_asset / initial_price
        return np.zeros((1, 1), dtype=np.float32)

    def _get_price_value(self, n: int, kind: str):
        n = max(0, min(n, len(self._close_offset) - 1))
        close = self._close_offset[n]
        if kind == "close":
            return close
        if kind == "open":
            return close - 0.05
        if kind == "high":
            return close + 0.1
        if kind == "low":
            return close - 0.1
        if kind == "volume":
            return 1000.0
        return close

    def step_for_backtest(self, _action):
        idx = self.date
        close = self._get_price_value(idx, "close")
        self.asset = self.balance + self.stock_owned * close
        info = {
            "close_price": close,
            "open_price": self._get_price_value(idx, "open"),
            "trade_value": 0.0,
            "uncertainty": None,
        }
        self.date += 1
        terminated = self.date > self.backtest_end
        return np.zeros((1, 1), dtype=np.float32), 0.0, terminated, False, info


class _FakePPOAgent:
    def __init__(self, *_args, **_kwargs):
        self.policy_old = object()
        self.device = "cpu"

    @staticmethod
    def load_config_from_checkpoint(_path):
        return {"architecture": "lstm_base", "hidden_dim": 16}

    def load(self, *_args, **_kwargs):
        return None

    def select_action(self, *_args, **_kwargs):
        return 0.0


def _build_raw_df():
    return pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "open": [6.9, 7.0, 7.1],
            "close": [6.95, 7.0, 7.1],
            "high": [7.1, 7.2, 7.3],
            "low": [6.8, 6.9, 7.0],
            "volume": [100, 120, 130],
        }
    )


def test_run_backtest_with_env_uses_asset_price_basis_for_baseline(monkeypatch):
    fake_env = _FakeEnv()
    request = SimpleNamespace(
        deterministic=True,
        initial_balance=fake_env.initial_balance,
        initial_stock_owned=fake_env.initial_stock_owned,
    )

    monkeypatch.setattr(backtest_module.os.path, "exists", lambda _p: True)
    monkeypatch.setattr(backtest_module, "read_stock_csv", lambda _p: _build_raw_df())

    result = backtest_module.run_backtest_with_env(
        env=fake_env,
        agent=SimpleNamespace(select_action=lambda *_args, **_kwargs: 0.0),
        is_llm_agent=False,
        checkpoint_input_dim=None,
        start_idx=1,
        end_idx=2,
        request=request,
    )

    rows = result["results"]
    first = rows[0]
    second = rows[1]

    assert first["close"] == pytest.approx(7.0)
    assert first["close_chart_basis"] == pytest.approx(7.0)
    assert first["close_asset_basis"] == pytest.approx(13.0)

    fee = backtest_module.ActionSpaceConfig.TRANSACTION_FEE
    first_price = 12.8  # idx=start_idx-1 的 close (asset basis)
    bh_shares = int(fake_env.initial_balance // (first_price * (1 + fee)))
    bh_cash = fake_env.initial_balance - bh_shares * first_price * (1 + fee)
    expected_baseline = bh_shares * first["close_asset_basis"] + bh_cash

    assert first["baseline_asset"] == pytest.approx(expected_baseline)
    assert first["asset_change"] == pytest.approx(2.0)
    assert second["asset_change"] == pytest.approx(2.0)


def test_run_range_backtest_with_env_uses_asset_price_basis_for_baseline(monkeypatch):
    fake_env = _FakeEnv()

    monkeypatch.setattr(backtest_module.os.path, "exists", lambda _p: True)
    monkeypatch.setattr(backtest_module, "read_stock_csv", lambda _p: _build_raw_df())
    monkeypatch.setattr(backtest_module, "create_backtest_env", lambda **_kwargs: fake_env)
    monkeypatch.setattr(backtest_module, "PPOAgent", _FakePPOAgent)

    request = backtest_module.RangeBacktestRequest(
        model_path="dummy_model.pth",
        stock_code="FAKE",
        start_date="2024-01-02",
        end_date="2024-01-03",
        seq_length=1,
        initial_balance=1000.0,
        initial_stock_owned=10,
        deterministic=True,
        agent_type="ppo",
    )

    result = asyncio.run(backtest_module._run_range_backtest_with_env(None, request))
    rows = result["results"]
    first = rows[0]
    second = rows[1]

    assert first["close"] == pytest.approx(7.0)
    assert first["close_chart_basis"] == pytest.approx(7.0)
    assert first["close_asset_basis"] == pytest.approx(13.0)

    # _run_range_backtest_with_env 使用 env.benchmark_shares（由 reset_for_backtest 设置）
    expected_baseline = fake_env.benchmark_shares * first["close_asset_basis"]
    assert first["baseline_asset"] == pytest.approx(expected_baseline)
    assert first["asset_change"] == pytest.approx(2.0)
    assert second["asset_change"] == pytest.approx(2.0)

    # 指标初始资产也应使用资产口径（env.initial_asset），而非图表 close
    assert result["metrics"]["initial_asset"] == pytest.approx(round(fake_env.initial_asset, 2))


def test_run_range_backtest_with_env_uses_request_dataset_and_checkpoint_seq_len(monkeypatch):
    fake_env = _FakeEnv()
    captured_env_kwargs = {}
    captured_model_config = {}

    class _CapturingPPOAgent:
        def __init__(self, *_args, **kwargs):
            captured_model_config["config"] = kwargs.get("model_config")
            self.policy_old = object()
            self.device = "cpu"

        @staticmethod
        def load_config_from_checkpoint(_path):
            return {
                "architecture": "itransformer",
                "seq_len": 5,
                "hidden_dim": 32,
                "dropout": 0.1,
                "residual_num_lstm": 2,
                "residual_num_fc": 2,
                "n_heads": 2,
                "d_ff": 128,
                "e_layers": 4,
            }

        def load(self, *_args, **_kwargs):
            return None

        def select_action(self, *_args, **_kwargs):
            return 0.0

    def _capture_create_backtest_env(**kwargs):
        captured_env_kwargs.update(kwargs)
        return fake_env

    monkeypatch.setattr(backtest_module.os.path, "exists", lambda _p: True)
    monkeypatch.setattr(backtest_module, "read_stock_csv", lambda _p: _build_raw_df())
    monkeypatch.setattr(backtest_module, "create_backtest_env", _capture_create_backtest_env)
    monkeypatch.setattr(backtest_module, "PPOAgent", _CapturingPPOAgent)

    request = backtest_module.RangeBacktestRequest(
        model_path="dummy_model.pth",
        stock_code="FAKE",
        start_date="2024-01-02",
        end_date="2024-01-03",
        seq_length=1,
        initial_balance=1000.0,
        initial_stock_owned=10,
        dataset="test",
        deterministic=True,
        agent_type="ppo",
    )

    asyncio.run(backtest_module._run_range_backtest_with_env(None, request))

    assert captured_env_kwargs["dataset"] == "test"
    assert captured_env_kwargs["initial_stock_owned"] == 10
    assert captured_env_kwargs["seq_length"] == 5

    model_config = captured_model_config["config"]
    assert model_config.seq_len == 5
    assert model_config.n_heads == 2
    assert model_config.d_ff == 128
    assert model_config.e_layers == 4
