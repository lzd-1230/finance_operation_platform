"""
Unit tests for date-based indexing in backtest.

Tests the conversion of date ranges to indices and the overall
date-based backtest workflow.
"""

import os
import sys

# Add parent directory to path
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

import pandas as pd
from datetime import datetime


class TestDateToIndexConversion:
    """Test date to index conversion functions."""

    def test_convert_dates_to_indices_basic(self):
        """Test basic date to index conversion."""
        from api.routes.backtest import _convert_dates_to_indices

        # Create sample data
        dates = pd.date_range('2024-01-01', periods=100, freq='D')
        df = pd.DataFrame({
            'date': dates,
            'close': range(100)
        })

        # Test conversion
        start_idx, end_idx = _convert_dates_to_indices(
            df, 'date', '2024-01-10', '2024-01-20', seq_length=10
        )

        assert start_idx is not None
        assert end_idx is not None
        assert start_idx >= 10  # Must be >= seq_length
        assert end_idx > start_idx
        assert df.iloc[start_idx]['date'] >= pd.Timestamp('2024-01-10')
        assert df.iloc[end_idx]['date'] <= pd.Timestamp('2024-01-20')
        print("[PASS] Basic date to index conversion")

    def test_convert_dates_to_indices_with_missing_dates(self):
        """Test handling of missing date range."""
        from api.routes.backtest import _convert_dates_to_indices

        dates = pd.date_range('2024-01-01', periods=100, freq='D')
        df = pd.DataFrame({
            'date': dates,
            'close': range(100)
        })

        # Test with date range that's partially outside data
        start_idx, end_idx = _convert_dates_to_indices(
            df, 'date', '2023-12-01', '2024-02-01', seq_length=10
        )

        # Should still work, clipped to available data
        assert start_idx is not None
        assert end_idx is not None
        print("[PASS] Handling of missing date range")

    def test_convert_dates_to_indices_empty_dates(self):
        """Test handling of empty date parameters."""
        from api.routes.backtest import _convert_dates_to_indices

        dates = pd.date_range('2024-01-01', periods=100, freq='D')
        df = pd.DataFrame({
            'date': dates,
            'close': range(100)
        })

        # Test with None dates
        start_idx, end_idx = _convert_dates_to_indices(
            df, 'date', None, None, seq_length=10
        )

        assert start_idx is None
        assert end_idx is None
        print("[PASS] Handling of empty date parameters")


class TestRangeBacktestRequest:
    """Test RangeBacktestRequest model."""

    def test_date_based_request(self):
        """Test creating request with date parameters."""
        from api.routes.backtest import RangeBacktestRequest

        request = RangeBacktestRequest(
            stock_code='600019',
            start_date='2024-01-01',
            end_date='2024-03-01',
            seq_length=10
        )

        assert request.stock_code == '600019'
        assert request.start_date == '2024-01-01'
        assert request.end_date == '2024-03-01'
        assert request.start_index is None
        assert request.end_index is None
        print("[PASS] Date-based request creation")

    def test_index_based_request(self):
        """Test creating request with index parameters (legacy)."""
        from api.routes.backtest import RangeBacktestRequest

        request = RangeBacktestRequest(
            stock_code='600019',
            start_index=100,
            end_index=200,
            seq_length=10
        )

        assert request.stock_code == '600019'
        assert request.start_index == 100
        assert request.end_index == 200
        assert request.start_date is None
        assert request.end_date is None
        print("[PASS] Index-based request creation (legacy)")


if __name__ == "__main__":
    print("=" * 60)
    print("Date-based backtest indexing tests")
    print("=" * 60)

    test_conv = TestDateToIndexConversion()
    test_conv.test_convert_dates_to_indices_basic()
    test_conv.test_convert_dates_to_indices_with_missing_dates()
    test_conv.test_convert_dates_to_indices_empty_dates()

    test_req = TestRangeBacktestRequest()
    test_req.test_date_based_request()
    test_req.test_index_based_request()

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
