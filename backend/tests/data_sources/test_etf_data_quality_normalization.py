from pathlib import Path

import numpy as np
import pandas as pd

from core.state_space import StateNormalizer
from data_sources.preprocessor import load_stock_data


def _write_etf_csv(path: Path, rows: int = 180) -> None:
    dates = pd.date_range("2024-01-01", periods=rows, freq="D")
    close = 0.60 + np.sin(np.arange(rows) / 8.0) * 0.03
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) + 0.01
    low = np.minimum(open_, close) - 0.01
    volume = 3_000_000_000 + np.arange(rows) * 10_000_000

    pd.DataFrame(
        {
            "日期": dates.strftime("%Y-%m-%d"),
            "股票代码": ["513130"] * rows,
            "开盘": open_,
            "收盘": close,
            "最高": high,
            "最低": low,
            "成交量": volume,
            "成交额": [0.0] * rows,
            "振幅": [1.0] * rows,
            "涨跌幅": [0.1] * rows,
            "涨跌额": [0.001] * rows,
            "换手率": [0.0] * rows,
        }
    ).to_csv(path, index=False, encoding="utf-8-sig")


def test_load_stock_data_repairs_zero_dominant_etf_amount(tmp_path):
    _write_etf_csv(tmp_path / "513130.csv")

    df, dropped = load_stock_data("513130", "raw", str(tmp_path))

    assert dropped > 0
    assert "成交额" in df.columns
    assert (df["成交额"] > 0).all()
    np.testing.assert_allclose(df["成交额"], df["成交量"] * df["收盘"], rtol=1e-6)


def test_state_normalizer_log_scales_market_liquidity_features():
    df = pd.DataFrame(
        {
            "成交量": [3_000_000_000, 8_000_000_000, 30_000_000_000],
            "成交额": [1_800_000_000, 4_800_000_000, 18_000_000_000],
            "obv": [-80_000_000_000, 0, 120_000_000_000],
            "收盘": [0.55, 0.60, 0.70],
        }
    )

    normalized = StateNormalizer().normalize(df)

    assert normalized["成交量"].abs().max() < 3.0
    assert normalized["成交额"].abs().max() < 3.0
    assert normalized["obv"].abs().max() < 3.0
    assert normalized["obv"].iloc[0] < 0
    assert normalized["收盘"].abs().max() < 0.02
