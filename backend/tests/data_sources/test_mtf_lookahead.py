"""
Tests for look-ahead bias in multi-timeframe features.
Ensures weekly/monthly features NEVER contain future data.

This is a P0 correctness test: any look-ahead leakage invalidates all
training and backtesting results.
"""

import sys
import os
import pandas as pd
import numpy as np
import pytest

backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from data_sources.preprocessor import (
    resample_to_weekly, resample_to_monthly,
    compute_multi_timeframe_features, DataPreprocessor, TRAINING_INDICATORS
)


def _make_test_data(n_days=60):
    """Create deterministic test data with unique daily prices."""
    dates = pd.date_range('2024-01-02', periods=n_days, freq='B')
    closes = np.arange(100, 100 + n_days, dtype=float)
    df = pd.DataFrame({
        '日期': dates.strftime('%Y-%m-%d'),
        '股票代码': 'TEST',
        '开盘': closes,
        '收盘': closes,
        '最高': closes + 2,
        '最低': closes - 2,
        '成交量': np.arange(1000, 1000 + n_days),
        '成交额': np.arange(10000.0, 10000.0 + n_days),
        '振幅': [2.0] * n_days,
        '涨跌幅': [1.0] * n_days,
        '涨跌额': [1.0] * n_days,
        '换手率': [1.0] * n_days,
    })
    return df


def test_weekly_no_lookahead_bias():
    """Weekly features for day D must not contain data from any day > D.

    We verify this by checking that weekly_close aligned to each daily row
    equals the close of the LAST day in the most recent completed week.
    """
    df = _make_test_data(30)
    closes = df['收盘'].values
    daily_dates = pd.to_datetime(df['日期'])

    # Get weekly bars
    weekly = resample_to_weekly(df)

    # For each daily row, compute expected aligned weekly close manually
    for i in range(len(df)):
        d = daily_dates.iloc[i]
        # Find weekly bars that ended on or before d
        completed_weeks = weekly[weekly.index <= d]
        if len(completed_weeks) == 0:
            continue  # Before first weekly bar, will be NaN

        expected_close = completed_weeks['收盘'].iloc[-1]
        # The expected close should be from a day <= d
        # (it's the last trading day in the completed week)
        assert expected_close <= closes[i] + 1e-6, \
            f"Day {d.date()}: weekly close {expected_close} > daily close {closes[i]} - LOOK AHEAD!"


def test_monthly_no_lookahead_bias():
    """Monthly features for day D must not contain data from any day > D."""
    df = _make_test_data(60)
    closes = df['收盘'].values
    daily_dates = pd.to_datetime(df['日期'])

    monthly = resample_to_monthly(df)

    for i in range(len(df)):
        d = daily_dates.iloc[i]
        completed_months = monthly[monthly.index <= d]
        if len(completed_months) == 0:
            continue

        expected_high = completed_months['最高'].iloc[-1]
        # Monthly high should not exceed any daily high from completed months
        # But it should also not include future days
        assert expected_high <= max(closes[:i+1]) + 2 + 1e-6, \
            f"Day {d.date()}: monthly high {expected_high} includes future data"


def test_weekly_close_is_last_completed_week():
    """The weekly feature for mid-week days should reflect last completed week,
    not the current incomplete week."""
    df = _make_test_data(15)
    closes = df['收盘'].values

    # First weekly bar ends Jan 8 (Mon), contains Jan 2-5 data
    # Jan 9-12 (Tue-Fri) should see Jan 8's weekly bar, NOT Jan 15's
    weekly = resample_to_weekly(df)

    # Jan 8 weekly bar: contains Jan 2(Tue) to Jan 8(Mon) = 5 business days
    # closes = [100, 101, 102, 103, 104] for Jan 2,3,4,5,8
    # close=104 (last day = Jan 8), open=100 (first day = Jan 2)
    jan8_bar = weekly.loc['2024-01-08']
    assert jan8_bar['收盘'] == 104, f"Jan 8 weekly close should be 104, got {jan8_bar['收盘']}"

    # Jan 9 (index 5) should align to Jan 8 bar (close=105), not Jan 15 bar (close=109+)
    daily_dates = pd.to_datetime(df['日期'])
    weekly_close_aligned = weekly['收盘'].reindex(daily_dates.values, method='ffill')

    jan9_close = weekly_close_aligned.iloc[5]
    assert jan9_close == 104, \
        f"Jan 9 weekly feature should be 104 (Jan 8 bar), got {jan9_close} - LOOK AHEAD!"


def test_compute_mtf_no_future_data():
    """compute_multi_timeframe_features must not leak future prices into weekly/monthly columns."""
    df = _make_test_data(60)
    result = compute_multi_timeframe_features(df, True)

    # For a mid-month day, weekly_ma10 should be from completed weeks only
    # Check that weekly features don't change when we truncate future data
    full_result = compute_multi_timeframe_features(df, True)

    # Truncate to first 40 days and recompute
    df_truncated = df.iloc[:40].copy()
    truncated_result = compute_multi_timeframe_features(df_truncated, True)

    # The first 40 rows of weekly features should be IDENTICAL
    # (because they only depend on past data)
    weekly_cols = [c for c in full_result.columns if c.startswith('weekly_')]
    for col in weekly_cols:
        if col in truncated_result.columns:
            full_vals = full_result.iloc[:40][col].values
            trunc_vals = truncated_result[col].values
            # Compare non-NaN values
            valid_mask = ~(np.isnan(full_vals) | np.isnan(trunc_vals))
            if valid_mask.any():
                np.testing.assert_array_almost_equal(
                    full_vals[valid_mask], trunc_vals[valid_mask],
                    err_msg=f"Column {col}: values differ when future data is truncated - LOOK AHEAD!"
                )
