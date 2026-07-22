"""
Tests for resample_to_weekly and resample_to_monthly functions.
Validates OHLCV aggregation rules and edge case handling.
"""

import sys
import os
import pandas as pd
import numpy as np
import pytest

backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from data_sources.preprocessor import resample_to_weekly, resample_to_monthly, read_stock_csv

CSV_PATH = os.path.join(backend_dir, 'database', 'stockData', '000001.csv')


def test_resample_to_weekly_basic():
    """Weekly resampling: row count ~daily/5, OHLC aggregation correct."""
    df = read_stock_csv(CSV_PATH)
    weekly = resample_to_weekly(df)

    # Row count should be roughly daily / 5
    assert len(weekly) > 0
    ratio = len(df) / len(weekly)
    assert 3 < ratio < 7, f"Expected ratio ~5, got {ratio:.1f} (daily={len(df)}, weekly={len(weekly)})"

    # Verify OHLC aggregation for the first weekly bar
    daily = df.copy()
    daily['日期'] = pd.to_datetime(daily['日期'])
    daily = daily.set_index('日期').sort_index()

    week_end = weekly.index[0]
    first_week = daily[daily.index <= week_end]

    assert abs(weekly.iloc[0]['开盘'] - first_week.iloc[0]['开盘']) < 1e-6, "open should be first"
    assert abs(weekly.iloc[0]['收盘'] - first_week.iloc[-1]['收盘']) < 1e-6, "close should be last"
    assert abs(weekly.iloc[0]['最高'] - first_week['最高'].max()) < 1e-6, "high should be max"
    assert abs(weekly.iloc[0]['最低'] - first_week['最低'].min()) < 1e-6, "low should be min"


def test_resample_to_monthly_basic():
    """Monthly resampling: row count ~daily/21, monthly high == max daily high."""
    df = read_stock_csv(CSV_PATH)
    monthly = resample_to_monthly(df)

    # Row count should be roughly daily / 21
    assert len(monthly) > 0
    ratio = len(df) / len(monthly)
    assert 15 < ratio < 28, f"Expected ratio ~21, got {ratio:.1f} (daily={len(df)}, monthly={len(monthly)})"

    # Verify monthly high equals max of daily highs within that month
    daily = df.copy()
    daily['日期'] = pd.to_datetime(daily['日期'])
    daily = daily.set_index('日期').sort_index()

    month_end = monthly.index[0]
    first_month = daily[daily.index <= month_end]

    assert abs(monthly.iloc[0]['最高'] - first_month['最高'].max()) < 1e-6, "monthly high should equal max daily high"


def test_resample_empty_df():
    """Empty DataFrame should not raise."""
    empty = pd.DataFrame(columns=['日期', '开盘', '收盘', '最高', '最低', '成交量', '成交额'])
    result_w = resample_to_weekly(empty)
    result_m = resample_to_monthly(empty)
    assert len(result_w) == 0
    assert len(result_m) == 0


def test_resample_short_data():
    """Only 3 days of data should not raise."""
    dates = pd.date_range('2024-01-01', periods=3, freq='B')
    short = pd.DataFrame({
        '日期': dates.strftime('%Y-%m-%d'),
        '开盘': [10.0, 20.0, 30.0],
        '收盘': [11.0, 21.0, 31.0],
        '最高': [15.0, 25.0, 35.0],
        '最低': [5.0, 15.0, 25.0],
        '成交量': [1000, 2000, 3000],
        '成交额': [10000.0, 20000.0, 30000.0],
    })
    result_w = resample_to_weekly(short)
    result_m = resample_to_monthly(short)
    assert len(result_w) >= 1
    assert len(result_m) >= 1
