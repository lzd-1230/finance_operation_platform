"""Tests for Stage1 supervised sample pool."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd


BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.config import EnvConfig, PathConfig, ReturnPredictionConfig, SystemConfig
from training.stage1_dataset_builder import build_stage1_supervised_pool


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
    rp = ReturnPredictionConfig(enabled=True, horizons=(1, 5, 10), threshold_return=0.01)

    pool = build_stage1_supervised_pool(config=config, return_pred_config=rp, session_id="ut")
    batches = pool.sample_batches(num_batches=4, batch_size=16, session_id="ut")

    assert pool.candidate_count > 0
    assert len(batches) == 4

    for batch in batches:
        states = batch["states"]
        targets = batch["targets"]
        masks = batch["masks"]
        assert states.dtype == np.float32
        assert targets.dtype == np.float32
        assert masks.dtype == np.float32
        assert states.shape[0] == 16
        assert states.shape[1] == 10
        assert states.shape[2] > 2  # feature dims + account dims
        assert targets.shape == (16, 3)
        assert masks.shape == (16, 3)
        assert np.all(np.isin(targets, [0.0, 1.0]))
        assert np.all(np.isin(masks, [0.0, 1.0]))
        assert np.all(masks.sum(axis=1) > 0.0)


def test_stage1_supervised_pool_tail_masks(tmp_path: Path):
    _write_stock_csv(tmp_path / "000001.csv", rows=180)
    config = _build_system_config(tmp_path)
    rp = ReturnPredictionConfig(enabled=True, horizons=(1, 50), threshold_return=0.01)

    pool = build_stage1_supervised_pool(config=config, return_pred_config=rp, session_id="ut")
    stock_idx, base_idx = pool.candidate_indices[-1]
    closes = pool.stocks[int(stock_idx)].closes
    _, masks = pool._compute_targets_masks(closes, int(base_idx))

    assert int(base_idx) + 50 >= len(closes)
    assert masks[0] == 1.0
    assert masks[1] == 0.0


def test_train_process_stage1_uses_supervised_pool():
    source = (BACKEND_DIR / "train_process.py").read_text(encoding="utf-8")
    assert "build_stage1_supervised_pool(" in source
    assert "build_stage1_dataset_batches(" not in source
