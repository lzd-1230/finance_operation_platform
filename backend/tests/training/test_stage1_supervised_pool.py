"""Tests for Stage1 supervised sample pool."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd


BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.config import EnvConfig, PathConfig, ReturnPredictionConfig, SystemConfig
from training.stage1_dataset_builder import (
    Stage1SupervisedPool,
    _StockCache,
    build_stage1_supervised_pool,
)


def _write_stock_csv(path: Path, rows: int = 320) -> None:
    dates = pd.date_range("2020-01-01", periods=rows, freq="D")
    close = np.linspace(10.0, 30.0, rows)
    open_ = close * 0.998
    high = close * 1.01
    low = close * 0.99
    volume = np.linspace(100000.0, 200000.0, rows)
    amount = close * volume

    df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "open": open_,
            "close": close,
            "high": high,
            "low": low,
            "volume": volume,
            "amount": amount,
        }
    )
    df.to_csv(path, index=False)


def _build_system_config(stock_data_path: Path, code: str = "000001") -> SystemConfig:
    return SystemConfig(
        env=EnvConfig(
            stock_list=[(code, "raw")],
            code=code,
            seq_length=10,
            initial_balance=100000.0,
            initial_stock_owned=0,
            random_init=False,
        ),
        paths=PathConfig(stock_data_path=str(stock_data_path)),
        train_mode=True,
    )


def test_stage1_supervised_pool_batch_shapes(tmp_path: Path):
    _write_stock_csv(tmp_path / "000001.csv", rows=320)
    config = _build_system_config(tmp_path)
    rp = ReturnPredictionConfig(
        enabled=True,
        horizons=(1, 5, 10),
        threshold_return=0.01,
        target_mode="threshold_binary",
    )

    pool = build_stage1_supervised_pool(config=config, return_pred_config=rp, session_id="ut")
    batches = pool.sample_batches(num_batches=4, batch_size=16, session_id="ut")

    assert pool.candidate_count > 0
    assert len(batches) == 4

    for batch in batches:
        states = batch["states"]
        targets = batch["targets"]
        masks = batch["masks"]
        action_targets = batch["action_targets"]
        action_masks = batch["action_masks"]
        assert states.dtype == np.float32
        assert targets.dtype == np.float32
        assert masks.dtype == np.float32
        assert action_targets.dtype == np.float32
        assert action_masks.dtype == np.float32
        assert states.shape[0] == 16
        assert states.shape[1] == 10
        assert states.shape[2] > 2  # feature dims + account dims
        assert targets.shape == (16, 3)
        assert masks.shape == (16, 3)
        assert action_targets.shape == (16, 1)
        assert action_masks.shape == (16, 1)
        assert np.all(np.isin(targets, [0.0, 1.0]))
        assert np.all(np.isin(masks, [0.0, 1.0]))
        assert np.all(np.isin(action_targets, [-1.0, 0.0, 1.0]))
        assert np.all(np.isin(action_masks, [0.0, 1.0]))
        assert np.all(masks.sum(axis=1) > 0.0)


def test_stage1_supervised_pool_tail_masks(tmp_path: Path):
    _write_stock_csv(tmp_path / "000001.csv", rows=180)
    config = _build_system_config(tmp_path)
    rp = ReturnPredictionConfig(
        enabled=True,
        horizons=(1, 50),
        threshold_return=0.01,
        target_mode="threshold_binary",
    )

    pool = build_stage1_supervised_pool(config=config, return_pred_config=rp, session_id="ut")
    stock_idx, base_idx = pool.candidate_indices[-1]
    closes = pool.stocks[int(stock_idx)].closes
    _, masks = pool._compute_targets_masks(closes, int(base_idx))

    assert int(base_idx) + 50 >= len(closes)
    assert masks[0] == 1.0
    assert masks[1] == 0.0


def test_stage1_direction_value_targets_are_single_tanh_scaled_return(tmp_path: Path):
    prices = [100.0, 120.0, 80.0]
    stock = _StockCache(
        code="000001",
        dataset="raw",
        states=np.ones((len(prices), 4), dtype=np.float32),
        closes=np.asarray(prices, dtype=np.float64),
        gaps=np.zeros((len(prices),), dtype=np.float32),
    )
    pool = Stage1SupervisedPool(
        stocks=[stock],
        candidate_indices=np.asarray([[0, 0]], dtype=np.int32),
        seq_length=0,
        horizons=(1, -1),
        threshold_return=0.20,
        target_mode="direction_value",
        direction_value_scale=float(np.log(1.2)),
    )

    up_targets, up_masks = pool._compute_targets_masks(stock.closes, 0)
    down_targets, down_masks = pool._compute_targets_masks(stock.closes, 1)

    assert up_targets.shape == (1,)
    assert up_masks.tolist() == [1.0]
    assert up_targets[0] > 0.75
    assert down_masks.tolist() == [1.0]
    assert down_targets[0] < -0.90


def test_stage1_large_trend_binary_masks_neutral_noise():
    prices = [100.0, 111.0, 102.0, 90.0]
    stock = _StockCache(
        code="000001",
        dataset="raw",
        states=np.ones((len(prices), 4), dtype=np.float32),
        closes=np.asarray(prices, dtype=np.float64),
        gaps=np.zeros((len(prices),), dtype=np.float32),
    )
    pool = Stage1SupervisedPool(
        stocks=[stock],
        candidate_indices=np.asarray([[0, 0]], dtype=np.int32),
        seq_length=0,
        horizons=(1, -1),
        threshold_return=0.10,
        target_mode="large_trend_binary",
    )

    up_targets, up_masks = pool._compute_targets_masks(stock.closes, 0)
    neutral_targets, neutral_masks = pool._compute_targets_masks(stock.closes, 1)
    down_targets, down_masks = pool._compute_targets_masks(stock.closes, 2)

    assert up_targets.shape == (1,)
    assert up_targets.tolist() == [1.0]
    assert up_masks.tolist() == [1.0]
    assert neutral_targets.tolist() == [0.0]
    assert neutral_masks.tolist() == [0.0]
    assert down_targets.tolist() == [0.0]
    assert down_masks.tolist() == [1.0]


def test_train_process_stage1_uses_supervised_pool():
    source = (BACKEND_DIR / "train_process.py").read_text(encoding="utf-8")
    assert "build_stage1_supervised_pool(" in source
    assert "build_stage1_dataset_batches(" not in source


def test_stage1_imitation_masks_empty_position_sell_label():
    rows = 32
    seq_length = 10
    closes = np.linspace(10.0, 12.0, rows, dtype=np.float64)
    stock = _StockCache(
        code="000001",
        dataset="raw",
        states=np.ones((rows, 4), dtype=np.float32),
        closes=closes,
        gaps=np.zeros((rows,), dtype=np.float32),
        rule_actions=np.asarray([0.0] * seq_length + [-1.0] + [0.0] * (rows - seq_length - 1), dtype=np.float32),
    )
    pool = Stage1SupervisedPool(
        stocks=[stock],
        candidate_indices=np.asarray([[0, seq_length]], dtype=np.int32),
        seq_length=seq_length,
        horizons=(1,),
        threshold_return=0.01,
        imitation_enabled=True,
        imitation_event_sample_ratio=0.0,
        initial_stock_owned=0,
        initial_balance=100000.0,
    )

    [batch] = pool.sample_batches(num_batches=1, batch_size=1, session_id="ut")

    assert batch["action_targets"][0, 0] == 0.0
    assert batch["action_masks"][0, 0] == 0.0
