"""
Tests for compute_multi_timeframe_features function.
Validates multi-timeframe indicator computation and alignment.
"""

import sys
import os
import pandas as pd
import pytest

backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from data_sources.preprocessor import compute_multi_timeframe_features, read_stock_csv

CSV_PATH = os.path.join(backend_dir, 'database', 'stockData', '000001.csv')


def test_compute_mtf_enabled():
    """compute_multi_timeframe_features(df, True) returns 23 more columns (13 weekly + 10 monthly)."""
    df = read_stock_csv(CSV_PATH)
    result = compute_multi_timeframe_features(df, True)

    new_cols = [c for c in result.columns if c not in df.columns]
    assert len(new_cols) == 23, f"Expected 23 new columns, got {len(new_cols)}: {new_cols}"


def test_compute_mtf_disabled():
    """compute_multi_timeframe_features(df, False) returns identical DataFrame (equals)."""
    df = read_stock_csv(CSV_PATH)
    result = compute_multi_timeframe_features(df, False)
    assert result.equals(df), "Disabled MTF should return identical DataFrame"


def test_mtf_no_nan_after_warmup():
    """After sufficient warmup (weekly BOLL needs 20 weeks ≈ 100 daily rows), no NaN."""
    df = read_stock_csv(CSV_PATH)
    result = compute_multi_timeframe_features(df, True)

    # Weekly BOLL needs 20 weekly bars ≈ 100 daily rows
    # Monthly BOLL needs 20 monthly bars ≈ 420 daily rows
    # Use a generous threshold of 500 rows
    after_warmup = result.iloc[500:]
    new_cols = [c for c in result.columns if c not in df.columns]

    for col in new_cols:
        nan_count = after_warmup[col].isna().sum()
        assert nan_count == 0, f"Column '{col}' has {nan_count} NaN values after warmup (row 500+)"


def test_mtf_column_names():
    """New columns should have weekly_ and monthly_ prefixes."""
    df = read_stock_csv(CSV_PATH)
    result = compute_multi_timeframe_features(df, True)

    new_cols = [c for c in result.columns if c not in df.columns]
    weekly_cols = [c for c in new_cols if c.startswith('weekly_')]
    monthly_cols = [c for c in new_cols if c.startswith('monthly_')]

    assert len(weekly_cols) == 13, f"Expected 13 weekly columns, got {len(weekly_cols)}: {weekly_cols}"
    assert len(monthly_cols) == 10, f"Expected 10 monthly columns, got {len(monthly_cols)}: {monthly_cols}"
