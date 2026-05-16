from datetime import date

import pandas as pd
import pytest

from scripts.daily_advice_data import DataFreshnessError, ensure_daily_advice_data_fresh


class _FakeSource:
    def __init__(self, rows):
        self.rows = pd.DataFrame(rows)
        self.calls = []

    def fetch_stock_data(self, **kwargs):
        self.calls.append(kwargs)
        return self.rows.copy()


class _RetrySource:
    def __init__(self, rows):
        self.rows = pd.DataFrame(rows)
        self.calls = []

    def fetch_stock_data(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            raise RuntimeError("short range failed")
        return self.rows.copy()


def _write_stock_csv(stock_dir, code, dates):
    rows = [
        {
            "日期": d,
            "股票代码": code,
            "开盘": 10.0,
            "收盘": 10.1,
            "最高": 10.2,
            "最低": 9.9,
            "成交量": 1000,
            "成交额": 10000,
            "振幅": 1.0,
            "涨跌幅": 0.1,
            "涨跌额": 0.01,
            "换手率": 0.5,
        }
        for d in dates
    ]
    pd.DataFrame(rows).to_csv(stock_dir / f"{code}.csv", index=False, encoding="utf-8-sig")


def test_ensure_daily_advice_data_fresh_appends_missing_t_minus_one(tmp_path):
    stock_dir = tmp_path / "stockData"
    stock_dir.mkdir()
    _write_stock_csv(stock_dir, "601919", ["2026-05-08", "2026-05-11"])

    source = _FakeSource(
        [
            {
                "日期": "2026-05-11",
                "股票代码": "601919",
                "开盘": 10.0,
                "收盘": 10.1,
                "最高": 10.2,
                "最低": 9.9,
                "成交量": 1000,
                "成交额": 10000,
                "振幅": 1.0,
                "涨跌幅": 0.1,
                "涨跌额": 0.01,
                "换手率": 0.5,
            },
            {
                "日期": "2026-05-12",
                "股票代码": "601919",
                "开盘": 10.2,
                "收盘": 10.3,
                "最高": 10.4,
                "最低": 10.1,
                "成交量": 1100,
                "成交额": 12000,
                "振幅": 1.0,
                "涨跌幅": 0.2,
                "涨跌额": 0.02,
                "换手率": 0.6,
            },
        ]
    )

    reports = ensure_daily_advice_data_fresh(
        ["601919"],
        str(stock_dir),
        target_date=date(2026, 5, 12),
        data_source=source,
    )

    updated = pd.read_csv(stock_dir / "601919.csv", encoding="utf-8-sig")
    assert reports[0]["status"] == "updated"
    assert reports[0]["latest_after"] == "2026-05-12"
    assert updated["日期"].tolist() == ["2026-05-08", "2026-05-11", "2026-05-12"]
    assert source.calls[0]["start_date"] == "20260511"
    assert source.calls[0]["end_date"] == "20260512"


def test_ensure_daily_advice_data_fresh_raises_when_still_stale(tmp_path):
    stock_dir = tmp_path / "stockData"
    stock_dir.mkdir()
    _write_stock_csv(stock_dir, "601919", ["2026-05-08"])
    source = _FakeSource([])

    with pytest.raises(DataFreshnessError) as exc:
        ensure_daily_advice_data_fresh(
            ["601919"],
            str(stock_dir),
            target_date=date(2026, 5, 12),
            data_source=source,
        )

    assert "601919" in str(exc.value)
    assert "2026-05-12" in str(exc.value)


def test_ensure_daily_advice_data_fresh_retries_with_wide_range_after_incremental_failure(tmp_path):
    stock_dir = tmp_path / "stockData"
    stock_dir.mkdir()
    _write_stock_csv(stock_dir, "601919", ["2026-05-08"])
    source = _RetrySource(
        [
            {
                "日期": "2026-05-12",
                "股票代码": "601919",
                "开盘": 10.2,
                "收盘": 10.3,
                "最高": 10.4,
                "最低": 10.1,
                "成交量": 1100,
                "成交额": 12000,
                "振幅": 1.0,
                "涨跌幅": 0.2,
                "涨跌额": 0.02,
                "换手率": 0.6,
            }
        ]
    )

    reports = ensure_daily_advice_data_fresh(
        ["601919"],
        str(stock_dir),
        target_date=date(2026, 5, 12),
        data_source=source,
    )

    assert reports[0]["status"] == "updated"
    assert source.calls[0]["start_date"] == "20260508"
    assert source.calls[1]["start_date"] == "20200101"
