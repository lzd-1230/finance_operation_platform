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
from envs.stock_day_env import SingleStockDayEnv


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


def test_stage1_raw_pool_uses_adjacent_long_history_datasets(tmp_path: Path):
    stock_data = tmp_path / "stockData"
    train_data = tmp_path / "trainDataset"
    test_data = tmp_path / "testDataset"
    stock_data.mkdir()
    train_data.mkdir()
    test_data.mkdir()

    _write_stock_csv(train_data / "000001.csv", rows=260)
    _write_stock_csv(test_data / "000001.csv", rows=120)
    _write_stock_csv(stock_data / "000001.csv", rows=40)

    config = _build_system_config(stock_data)
    rp = ReturnPredictionConfig(
        enabled=True,
        horizons=(20, -20),
        threshold_return=0.20,
        target_mode="event_triclass",
        stage1_imitation_enabled=False,
    )

    pool = build_stage1_supervised_pool(config=config, return_pred_config=rp, session_id="ut")

    assert len(pool.stocks[0].closes) > 40
    assert pool.candidate_count > 40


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


def _make_env_for_return_targets(
    prices,
    *,
    horizons,
    threshold_return,
    target_mode,
    pivot_event_tolerance=0.03,
    pivot_event_radius=3,
    pivot_event_merge_gap=None,
    pivot_event_lookback=None,
):
    env = object.__new__(SingleStockDayEnv)
    env.df = pd.DataFrame(
        {
            "close": np.asarray(prices, dtype=np.float64),
            "open": np.asarray(prices, dtype=np.float64),
            "high": np.asarray(prices, dtype=np.float64),
            "low": np.asarray(prices, dtype=np.float64),
        }
    )
    env.price_col_map = {"close": 0, "open": 1, "high": 2, "low": 3}
    env.current_price_offset = 0.0
    env.backtest_mode = True
    env.return_pred_horizons = tuple(horizons)
    env.return_pred_threshold = threshold_return
    env.return_pred_target_mode = target_mode
    env.return_pred_direction_value_scale = float(np.log(1.2))
    env.return_pred_pivot_event_tolerance = pivot_event_tolerance
    env.return_pred_pivot_event_radius = pivot_event_radius
    env.return_pred_pivot_event_merge_gap = pivot_event_merge_gap
    env.return_pred_pivot_event_lookback = pivot_event_lookback
    return env


def test_stage1_and_env_threshold_binary_dual_event_targets_match():
    prices = [100.0, 122.0, 95.0, 80.0]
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
        target_mode="threshold_binary",
    )
    env = _make_env_for_return_targets(
        prices,
        horizons=(1, -1),
        threshold_return=0.20,
        target_mode="threshold_binary",
    )

    for idx in (0, 1, 2):
        env.date = idx
        stage1_targets, stage1_masks = pool._compute_targets_masks(stock.closes, idx)
        env_targets, env_masks = env._compute_return_targets()
        np.testing.assert_array_equal(env_targets, stage1_targets)
        np.testing.assert_array_equal(env_masks, stage1_masks)


def test_stage1_and_env_event_triclass_targets_match():
    prices = [100.0, 130.0, 110.0, 70.0]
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
        target_mode="event_triclass",
    )
    env = _make_env_for_return_targets(
        prices,
        horizons=(1, -1),
        threshold_return=0.20,
        target_mode="event_triclass",
    )

    expected = {
        0: [0.0, 0.0, 1.0],  # +30% => up event
        1: [0.0, 1.0, 0.0],  # -15.4% from 130 to 110 is neutral
        2: [1.0, 0.0, 0.0],  # -27.1% => down event
    }
    for idx in (0, 1, 2):
        env.date = idx
        stage1_targets, stage1_masks = pool._compute_targets_masks(stock.closes, idx)
        env_targets, env_masks = env._compute_return_targets()
        np.testing.assert_array_equal(stage1_targets, np.asarray(expected[idx], dtype=np.float32))
        np.testing.assert_array_equal(env_targets, stage1_targets)
        np.testing.assert_array_equal(stage1_masks, np.ones((3,), dtype=np.float32))
        np.testing.assert_array_equal(env_masks, stage1_masks)


def test_pivot_event_triclass_marks_top_before_large_drawdown():
    prices = [
        10.0, 10.4, 10.8, 11.3, 11.9, 12.6, 13.2,
        12.7, 12.1, 11.5, 10.8, 10.1, 9.4, 8.9, 8.5,
        8.7, 8.9, 9.0, 9.1, 9.2,
    ]
    stock = _StockCache(
        code="000001",
        dataset="raw",
        states=np.ones((len(prices), 4), dtype=np.float32),
        closes=np.asarray(prices, dtype=np.float64),
        gaps=np.zeros((len(prices),), dtype=np.float32),
    )
    pool = Stage1SupervisedPool(
        stocks=[stock],
        candidate_indices=np.asarray([[0, 6]], dtype=np.int32),
        seq_length=0,
        horizons=(8, -8),
        threshold_return=0.20,
        target_mode="pivot_event_triclass",
    )

    peak_targets, peak_masks = pool._compute_targets_masks(stock.closes, 6)
    late_targets, late_masks = pool._compute_targets_masks(stock.closes, 10)

    np.testing.assert_array_equal(peak_targets, np.asarray([1.0, 0.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(peak_masks, np.ones((3,), dtype=np.float32))
    np.testing.assert_array_equal(late_targets, np.asarray([0.0, 1.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(late_masks, np.ones((3,), dtype=np.float32))


def test_stage1_and_env_pivot_event_triclass_targets_match():
    prices = [
        10.0, 9.7, 9.4, 9.1, 8.8, 9.3, 10.1,
        10.9, 11.7, 12.3, 12.7, 12.2, 11.6, 10.8,
    ]
    stock = _StockCache(
        code="000001",
        dataset="raw",
        states=np.ones((len(prices), 4), dtype=np.float32),
        closes=np.asarray(prices, dtype=np.float64),
        gaps=np.zeros((len(prices),), dtype=np.float32),
    )
    pool = Stage1SupervisedPool(
        stocks=[stock],
        candidate_indices=np.asarray([[0, 4]], dtype=np.int32),
        seq_length=0,
        horizons=(8, -8),
        threshold_return=0.20,
        target_mode="pivot_event_triclass",
    )
    env = _make_env_for_return_targets(
        prices,
        horizons=(8, -8),
        threshold_return=0.20,
        target_mode="pivot_event_triclass",
    )

    for idx in (4, 10, 12):
        env.date = idx
        stage1_targets, stage1_masks = pool._compute_targets_masks(stock.closes, idx)
        env_targets, env_masks = env._compute_return_targets()
        np.testing.assert_array_equal(env_targets, stage1_targets)
        np.testing.assert_array_equal(env_masks, stage1_masks)


def test_env_pivot_event_triclass_uses_resolved_close_column_names():
    prices = [
        10.0, 10.4, 10.8, 11.3, 11.9, 12.6, 13.2,
        12.7, 12.1, 11.5, 10.8, 10.1, 9.4, 8.9, 8.5,
    ]
    env = object.__new__(SingleStockDayEnv)
    env.df = pd.DataFrame(
        {
            "开盘": np.asarray(prices, dtype=np.float64),
            "收盘": np.asarray(prices, dtype=np.float64),
            "最高": np.asarray(prices, dtype=np.float64),
            "最低": np.asarray(prices, dtype=np.float64),
        }
    )
    env.price_col_map = {"close": 1, "open": 0, "high": 2, "low": 3}
    env.current_price_offset = 0.0
    env.backtest_mode = True
    env.return_pred_horizons = (8, -8)
    env.return_pred_threshold = 0.20
    env.return_pred_target_mode = "pivot_event_triclass"
    env.return_pred_direction_value_scale = float(np.log(1.2))
    env.return_pred_pivot_event_tolerance = 0.03
    env.return_pred_pivot_event_radius = 3
    env.return_pred_pivot_event_merge_gap = None
    env.return_pred_pivot_event_lookback = None
    env.date = 6

    targets, masks = env._compute_return_targets()

    np.testing.assert_array_equal(targets, np.asarray([1.0, 0.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(masks, np.ones((3,), dtype=np.float32))


def test_pivot_event_triclass_custom_radius_is_shared_by_stage1_and_env():
    prices = [
        10.0, 10.4, 10.8, 11.3, 11.9, 12.6, 13.2,
        12.7, 12.1, 11.5, 10.8, 10.1, 9.4, 8.9, 8.5,
    ]
    stock = _StockCache(
        code="000001",
        dataset="raw",
        states=np.ones((len(prices), 4), dtype=np.float32),
        closes=np.asarray(prices, dtype=np.float64),
        gaps=np.zeros((len(prices),), dtype=np.float32),
    )
    pool = Stage1SupervisedPool(
        stocks=[stock],
        candidate_indices=np.asarray([[0, 6]], dtype=np.int32),
        seq_length=0,
        horizons=(8, -8),
        threshold_return=0.20,
        target_mode="pivot_event_triclass",
        pivot_event_radius=0,
    )
    env = _make_env_for_return_targets(
        prices,
        horizons=(8, -8),
        threshold_return=0.20,
        target_mode="pivot_event_triclass",
        pivot_event_radius=0,
    )

    env.date = 6
    stage1_peak, stage1_peak_mask = pool._compute_targets_masks(stock.closes, 6)
    env_peak, env_peak_mask = env._compute_return_targets()
    np.testing.assert_array_equal(env_peak, stage1_peak)
    np.testing.assert_array_equal(env_peak_mask, stage1_peak_mask)

    env.date = 5
    stage1_neighbor, stage1_neighbor_mask = pool._compute_targets_masks(stock.closes, 5)
    env_neighbor, env_neighbor_mask = env._compute_return_targets()
    np.testing.assert_array_equal(stage1_neighbor, np.asarray([0.0, 1.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(env_neighbor, stage1_neighbor)
    np.testing.assert_array_equal(env_neighbor_mask, stage1_neighbor_mask)


def test_stage1_and_env_large_trend_binary_masks_neutral_consistently():
    prices = [100.0, 105.0, 120.0, 85.0]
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
        horizons=(1,),
        threshold_return=0.10,
        target_mode="large_trend_binary",
    )
    env = _make_env_for_return_targets(
        prices,
        horizons=(1,),
        threshold_return=0.10,
        target_mode="large_trend_binary",
    )

    for idx in (0, 1, 2):
        env.date = idx
        stage1_targets, stage1_masks = pool._compute_targets_masks(stock.closes, idx)
        env_targets, env_masks = env._compute_return_targets()
        np.testing.assert_array_equal(env_targets, stage1_targets)
        np.testing.assert_array_equal(env_masks, stage1_masks)


def test_train_process_stage1_uses_supervised_pool():
    source = (BACKEND_DIR / "train_process.py").read_text(encoding="utf-8")
    assert "build_stage1_supervised_pool(" in source
    assert "build_stage1_dataset_batches(" not in source


def test_train_process_stage1_validation_uses_natural_sampling():
    source = (BACKEND_DIR / "train_process.py").read_text(encoding="utf-8")
    val_start = source.index("phase=\"val_build\"")
    val_end = source.index("Stage1 validation dataset ready", val_start)
    val_build = source[val_start:val_end]
    assert "imitation_event_sample_ratio=0.0" in val_build


def test_train_process_event_triclass_train_sampling_defaults_to_natural_distribution():
    source = (BACKEND_DIR / "train_process.py").read_text(encoding="utf-8")
    assert '"stage1_imitation_event_sample_ratio",' in source
    assert "0.0 if return_pred_is_triclass else 0.25" in source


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
