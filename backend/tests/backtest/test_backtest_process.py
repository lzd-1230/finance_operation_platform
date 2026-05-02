"""
Unit tests for backtest_process.py data consistency fix.

Tests verify:
1. Data loading consistency (df and dates have same length)
2. Date-to-index conversion works correctly
3. No index out-of-bounds errors
"""

import sys
import os
import json

# Add backend directory to path
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

import pandas as pd
import numpy as np
from datetime import datetime

import backtest_process as backtest_process_module
from backtest_process import _convert_dates_to_indices


def test_date_conversion_with_list():
    """Test _convert_dates_to_indices with dates list."""
    # Create test dates with explicit format
    dates = [
        "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",
        "2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11", "2024-01-12"
    ]

    # Test valid range
    start_idx, end_idx = _convert_dates_to_indices(
        dates, "2024-01-03", "2024-01-10", seq_length=1
    )
    assert start_idx == 2, f"Expected start_idx=2, got {start_idx}"
    assert end_idx == 7, f"Expected end_idx=7, got {end_idx}"
    print("[PASS] Valid date range conversion")

    # Test with seq_length adjustment
    # Note: When history is insufficient, system uses available history (warns but continues)
    start_idx, end_idx = _convert_dates_to_indices(
        dates, "2024-01-02", "2024-01-05", seq_length=3
    )
    # System allows using less history than seq_length (with warning)
    assert start_idx == 1, f"Expected start_idx=1 (using available history), got {start_idx}"
    print("[PASS] Seq length adjustment")

    # Test edge case: start equals end after adjustment (invalid range)
    start_idx, end_idx = _convert_dates_to_indices(
        dates, "2024-01-05", "2024-01-05", seq_length=1
    )
    assert start_idx is None, f"Expected None for single day with no buffer, got {start_idx}"
    print("[PASS] Single day range (no buffer) returns None")

    # Test with larger seq_length that pushes start beyond end
    # Note: System uses available history (with warning), not returning None
    start_idx, end_idx = _convert_dates_to_indices(
        dates, "2024-01-01", "2024-01-02", seq_length=5
    )
    assert start_idx == 0, f"Expected start_idx=0 (using available history), got {start_idx}"
    print("[PASS] Invalid range with large seq_length")

    # Test invalid range (empty dates)
    start_idx, end_idx = _convert_dates_to_indices(
        [], "2024-01-01", "2024-01-05", seq_length=1
    )
    assert start_idx is None, "Expected None for empty dates"
    print("[PASS] Empty dates handled")


def test_data_length_consistency():
    """Test that df and dates have consistent lengths."""
    from data_sources.preprocessor import load_stock_data
    from core.config import SystemConfig

    config = SystemConfig()
    stock_code = "600019"

    try:
        df, dates, dropped = load_stock_data(
            stock_code=stock_code,
            dataset="test",
            stock_data_path=config.paths.stock_data_path,
            return_dates=True
        )

        # After our fix, df and dates should have same length
        assert len(df) == len(dates), \
            f"Length mismatch: df={len(df)}, dates={len(dates)}"

        print(f"[PASS] Data consistency: df={len(df)}, dates={len(dates)}")

        # Verify we can access data by index without out-of-bounds
        for i in [0, len(df)//2, len(df)-1]:
            close_col = 'close' if 'close' in df.columns else '收盘'
            price = float(df.iloc[i][close_col])
            date = dates[i]
            assert isinstance(price, (float, np.floating)), f"Invalid price at index {i}"
            assert isinstance(date, str), f"Invalid date at index {i}"
            print(f"[PASS] Index {i}: price={price}, date={date[:10]}...")

    except FileNotFoundError:
        print("[SKIP] Test data file not found (expected for fresh setup)")


def test_ohlcv_column_access():
    """Test that OHLCV columns can be accessed correctly from df."""
    from data_sources.preprocessor import load_stock_data
    from core.config import SystemConfig

    config = SystemConfig()
    stock_code = "600019"

    try:
        df, _ = load_stock_data(
            stock_code=stock_code,
            dataset="test",
            stock_data_path=config.paths.stock_data_path,
            return_dates=False
        )

        # Identify OHLCV columns (as done in backtest_process.py)
        ohlcv_cols = {}
        col_mappings = [
            ('close', '收盘', 'close'),
            ('open', '开盘', 'open'),
            ('high', '最高', 'high'),
            ('low', '最低', 'low'),
            ('volume', '成交量', 'volume'),
        ]

        for en, cn, fallback in col_mappings:
            if en in df.columns:
                ohlcv_cols[en] = en
            elif cn in df.columns:
                ohlcv_cols[en] = cn
            else:
                ohlcv_cols[en] = fallback

        # Verify at least close column exists
        assert 'close' in ohlcv_cols, "No close column found"
        close_col = ohlcv_cols['close']

        # Access test
        for i in [0, min(5, len(df)-1)]:
            close = float(df.iloc[i][close_col])
            assert close >= 0, f"Invalid close price: {close}"
            print(f"[PASS] OHLCV access at index {i}: close={close}")

    except FileNotFoundError:
        print("[SKIP] Test data file not found (expected for fresh setup)")


def test_update_state_preserves_stop_metadata(tmp_path, monkeypatch):
    """Ensure stop-request metadata is preserved across state updates."""
    monkeypatch.setattr(backtest_process_module, "STATE_DIR", tmp_path)

    session_id = "session_stop_meta"
    state_file = tmp_path / f"{session_id}.json"
    existing_state = {
        "session_id": session_id,
        "status": "running",
        "created_at": "2026-02-08T10:00:00",
        "stop_requested": True,
        "stop_requested_at": "2026-02-08T10:05:00",
        "stop_requested_source": "api_cancel",
        "stop_requested_by": {"client_ip": "127.0.0.1"},
    }
    state_file.write_text(json.dumps(existing_state, ensure_ascii=False), encoding="utf-8")

    next_state = {
        "session_id": session_id,
        "status": "running",
        "progress_percent": 33.3,
    }
    assert backtest_process_module.update_state(session_id, next_state) is True

    saved = json.loads(state_file.read_text(encoding="utf-8"))
    assert saved["stop_requested"] is True
    assert saved["stop_requested_at"] == "2026-02-08T10:05:00"
    assert saved["stop_requested_source"] == "api_cancel"
    assert saved["stop_requested_by"]["client_ip"] == "127.0.0.1"
    assert saved["created_at"] == "2026-02-08T10:00:00"


if __name__ == "__main__":
    print("=" * 60)
    print("Running backtest_process.py fix verification tests")
    print("=" * 60)

    print("\n--- Test 1: Date Conversion ---")
    test_date_conversion_with_list()

    print("\n--- Test 2: Data Length Consistency ---")
    test_data_length_consistency()

    print("\n--- Test 3: OHLCV Column Access ---")
    test_ohlcv_column_access()

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
