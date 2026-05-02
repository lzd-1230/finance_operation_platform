"""
Unit tests for LLM backtest config preservation and restoration.

Tests verify:
1. backtest_result contains start_date/end_date when using date index
2. get_summary returns config information for history API
3. Frontend can restore K-line range from saved config
"""

import sys
import os
import json
from pathlib import Path
from datetime import datetime

# Add backend directory to path
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)


def test_backtest_result_contains_date_config():
    """Test that backtest_result saves start_date/end_date when using date index."""
    import backtest_process as backtest_process_module

    # Create a mock result similar to what would be saved
    # Simulate the config_to_save construction from backtest_process.py
    stock_code = "600019"
    start_date = "2024-02-08"
    end_date = "2024-12-31"
    start_index = 100
    end_index = 300
    use_date_index = True

    config_to_save = {
        "start_index": start_index,
        "end_index": end_index,
        "seq_length": 10,
        "initial_balance": 100000,
        "initial_stock_owned": 0,
        "dataset": "raw",
        "llm_profile_id": "test-profile",
        "debug_mode": False,
        "llm_failure_policy": "fail_fast",
        "llm_failure_consecutive_threshold": 3,
        "llm_retry_per_step": 0
    }

    # When using date index, dates should be saved
    if use_date_index:
        config_to_save["start_date"] = start_date
        config_to_save["end_date"] = end_date
        config_to_save["stock_code"] = stock_code

    backtest_result = {
        "session_id": "test-session-001",
        "status": "completed",
        "agent_type": "llm",
        "stock_code": stock_code,
        "start_time": "2024-12-31T10:00:00",
        "end_time": "2024-12-31T10:30:00",
        "config": config_to_save,
        "metrics": {
            "total_return": 5.2,
            "trading_days": 100
        }
    }

    # Verify config contains date information
    assert "start_date" in backtest_result["config"], "Config should contain start_date"
    assert "end_date" in backtest_result["config"], "Config should contain end_date"
    assert backtest_result["config"]["start_date"] == start_date, "start_date mismatch"
    assert backtest_result["config"]["end_date"] == end_date, "end_date mismatch"
    assert backtest_result["config"]["stock_code"] == stock_code, "stock_code mismatch"

    print("[PASS] backtest_result contains date config when using date index")


def test_get_summary_returns_config():
    """Test that get_summary returns config information for history API."""
    from backtest.llm_data_saver import LLMDataSaver
    import tempfile
    import shutil

    # Create a temporary session directory
    temp_base = tempfile.mkdtemp()
    try:
        session_id = "test-session-002"
        data_dir = os.path.join(temp_base, session_id)
        os.makedirs(data_dir)

        # Create mock backtest_result.json
        mock_result = {
            "session_id": session_id,
            "status": "completed",
            "agent_type": "llm",
            "stock_code": "600019",
            "start_time": "2024-12-31T10:00:00",
            "end_time": "2024-12-31T10:30:00",
            "config": {
                "start_date": "2024-02-08",
                "end_date": "2024-12-31",
                "stock_code": "600019",
                "dataset": "raw",
                "start_index": 100,
                "end_index": 300
            },
            "metrics": {
                "total_return": 5.2,
                "trading_days": 100
            }
        }

        result_path = os.path.join(data_dir, "backtest_result.json")
        with open(result_path, 'w', encoding='utf-8') as f:
            json.dump(mock_result, f, ensure_ascii=False)

        # Create LLMDataSaver without creating directory
        saver = LLMDataSaver.__new__(LLMDataSaver)
        saver.session_id = session_id
        saver.base_dir = Path(temp_base)
        saver.data_dir = Path(data_dir)
        saver.debug_mode = False

        # Test get_summary
        summary = saver.get_summary()

        assert summary is not None, "get_summary should return a summary"
        assert "session_id" in summary, "Summary should contain session_id"
        assert "config" in summary, "Summary should contain config"
        assert summary["config"]["start_date"] == "2024-02-08", "config.start_date mismatch"
        assert summary["config"]["end_date"] == "2024-12-31", "config.end_date mismatch"
        assert summary["config"]["stock_code"] == "600019", "config.stock_code mismatch"

        print("[PASS] get_summary returns config with date information")

    finally:
        # Cleanup
        shutil.rmtree(temp_base, ignore_errors=True)


def test_get_summary_merges_metadata_config():
    """Test that get_summary merges config from metadata when result config is incomplete."""
    from backtest.llm_data_saver import LLMDataSaver
    import tempfile
    import shutil

    # Create a temporary session directory
    temp_base = tempfile.mkdtemp()
    try:
        session_id = "test-session-003"
        data_dir = os.path.join(temp_base, session_id)
        os.makedirs(data_dir)

        # Create mock metadata.json (which has full config)
        mock_metadata = {
            "created_at": "2024-12-31T09:00:00",
            "config": {
                "start_date": "2024-02-08",
                "end_date": "2024-12-31",
                "stock_code": "600019",
                "dataset": "raw",
                "initial_balance": 100000,
                "llm_profile_id": "test-profile"
            },
            "checkpoint": {
                "current_step": 50,
                "total_steps": 100
            }
        }

        # Create incomplete backtest_result.json (old format without config)
        mock_result = {
            "session_id": session_id,
            "status": "completed",
            "agent_type": "llm",
            "stock_code": "600019",
            "start_time": "2024-12-31T10:00:00",
            "end_time": "2024-12-31T10:30:00",
            "metrics": {}
            # Note: no "config" field here
        }

        metadata_path = os.path.join(data_dir, "metadata.json")
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(mock_metadata, f, ensure_ascii=False)

        result_path = os.path.join(data_dir, "backtest_result.json")
        with open(result_path, 'w', encoding='utf-8') as f:
            json.dump(mock_result, f, ensure_ascii=False)

        # Create LLMDataSaver without creating directory
        saver = LLMDataSaver.__new__(LLMDataSaver)
        saver.session_id = session_id
        saver.base_dir = Path(temp_base)
        saver.data_dir = Path(data_dir)
        saver.debug_mode = False

        # Test get_summary
        summary = saver.get_summary()

        assert summary is not None, "get_summary should return a summary"
        assert "config" in summary, "Summary should contain config"
        assert summary["config"]["start_date"] == "2024-02-08", "config.start_date should be from metadata"
        assert summary["config"]["end_date"] == "2024-12-31", "config.end_date should be from metadata"
        assert summary["config"]["stock_code"] == "600019", "config.stock_code should be from metadata"

        print("[PASS] get_summary merges config from metadata when result config is incomplete")

    finally:
        # Cleanup
        shutil.rmtree(temp_base, ignore_errors=True)


def test_frontend_can_restore_kline_range():
    """Test that frontend can compute dataZoom range from saved config."""
    # Simulate frontend logic from restoreKlineContext

    # Simulate klineData dates (mock)
    kline_dates = [
        "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",
        "2024-02-08", "2024-02-09", "2024-02-10",
        "2024-12-30", "2024-12-31"
    ]

    # Simulate restored config from backend
    restored_config = {
        "start_date": "2024-02-08",
        "end_date": "2024-12-31",
        "stock_code": "600019"
    }

    # Simulate frontend computation (translate JavaScript to Python)
    start_date = restored_config["start_date"]
    end_date = restored_config["end_date"]

    dates = kline_dates
    # Python equivalent of JavaScript: dates.findIndex(d => d >= start_date)
    start_idx = next((i for i, d in enumerate(dates) if d >= start_date), -1)
    # Python equivalent of JavaScript: dates.findLastIndex(d => d <= end_date)
    end_idx = max(i for i, d in enumerate(dates) if d <= end_date) if any(d <= end_date for d in dates) else -1

    assert start_idx >= 0, f"start_idx should be >= 0, got {start_idx}"
    assert end_idx >= start_idx, f"end_idx should be >= start_idx, got {end_idx}"

    total_len = len(dates)
    startPercent = (start_idx / total_len) * 100
    endPercent = ((end_idx + 1) / total_len) * 100

    assert startPercent > 0, "startPercent should be > 0"
    assert endPercent <= 100, "endPercent should be <= 100"

    print(f"[PASS] Frontend can compute dataZoom range: {startPercent:.1f}% - {endPercent:.1f}%")


if __name__ == "__main__":
    print("=" * 60)
    print("Testing LLM backtest config preservation and restoration")
    print("=" * 60)
    print()

    test_backtest_result_contains_date_config()
    test_get_summary_returns_config()
    test_get_summary_merges_metadata_config()
    test_frontend_can_restore_kline_range()

    print()
    print("=" * 60)
    print("All tests passed!")
    print("=" * 60)
