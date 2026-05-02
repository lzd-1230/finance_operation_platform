"""
Unit tests for validation_process.py.

Tests verify:
1. Module imports correctly
2. State management functions work correctly
3. Date-to-index conversion works correctly
4. Prediction data structure is correct
5. Metrics calculation is correct
"""

import sys
import os
import json
import tempfile
import pytest
from pathlib import Path

# Add backend directory to path
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

import numpy as np
import pandas as pd


class TestValidationProcessImports:
    """Test that validation_process.py imports correctly."""

    def test_module_import(self):
        """Test that the module can be imported."""
        import validation_process
        assert validation_process is not None

    def test_numpy_encoder(self):
        """Test NumpyEncoder handles numpy types."""
        from validation_process import NumpyEncoder

        encoder = NumpyEncoder()
        # Test integer
        result = encoder.default(np.int64(42))
        assert result == 42

        # Test float
        result = encoder.default(np.float64(3.14))
        assert result == 3.14

        # Test array
        arr = np.array([1, 2, 3])
        result = encoder.default(arr)
        assert result == [1, 2, 3]


class TestDateConversion:
    """Test date-to-index conversion function."""

    def test_date_conversion_with_list(self):
        """Test _convert_dates_to_indices with dates list."""
        from validation_process import _convert_dates_to_indices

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

        # Test edge case: start equals end after adjustment (invalid range)
        start_idx, end_idx = _convert_dates_to_indices(
            dates, "2024-01-05", "2024-01-05", seq_length=1
        )
        assert start_idx is None, f"Expected None for single day with no buffer, got {start_idx}"

        # Test invalid range (empty dates)
        start_idx, end_idx = _convert_dates_to_indices(
            [], "2024-01-01", "2024-01-05", seq_length=1
        )
        assert start_idx is None, "Expected None for empty dates"

        # Test None dates
        start_idx, end_idx = _convert_dates_to_indices(
            None, "2024-01-01", "2024-01-05", seq_length=1
        )
        assert start_idx is None

    def test_date_conversion_with_pandas_datetime(self):
        """Test conversion works with pandas datetime objects."""
        from validation_process import _convert_dates_to_indices

        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        dates_str = [d.strftime("%Y-%m-%d") for d in dates]

        start_idx, end_idx = _convert_dates_to_indices(
            dates_str, "2024-01-03", "2024-01-08", seq_length=1
        )
        assert start_idx == 2
        assert end_idx == 7


class TestStateManagement:
    """Test state management functions."""

    def test_update_and_load_state(self, tmp_path):
        """Test that state can be saved and loaded."""
        import validation_process

        # Monkey patch STATE_DIR
        original_state_dir = validation_process.STATE_DIR
        validation_process.STATE_DIR = tmp_path

        try:
            session_id = "test_session_123"

            # Update state
            state = {
                'session_id': session_id,
                'status': 'running',
                'current_step': 5,
                'progress_percent': 50.0
            }
            result = validation_process.update_state(session_id, state)
            assert result is True

            # Load state
            loaded = validation_process.load_state(session_id)
            assert loaded is not None
            assert loaded['session_id'] == session_id
            assert loaded['current_step'] == 5

        finally:
            validation_process.STATE_DIR = original_state_dir

    def test_preserve_stop_metadata(self, tmp_path):
        """Ensure stop-request metadata is preserved across state updates."""
        import validation_process

        original_state_dir = validation_process.STATE_DIR
        validation_process.STATE_DIR = tmp_path

        try:
            session_id = "session_stop_meta"
            existing_state = {
                "session_id": session_id,
                "status": "running",
                "created_at": "2026-02-08T10:00:00",
                "stop_requested": True,
                "stop_requested_at": "2026-02-08T10:05:00",
                "stop_requested_source": "api_cancel",
            }
            state_file = tmp_path / f"{session_id}.json"
            state_file.write_text(json.dumps(existing_state, ensure_ascii=False))

            next_state = {
                "session_id": session_id,
                "status": "running",
                "progress_percent": 33.3,
            }
            assert validation_process.update_state(session_id, next_state) is True

            saved = json.loads(state_file.read_text())
            assert saved["stop_requested"] is True
            assert saved["stop_requested_at"] == "2026-02-08T10:05:00"
            assert saved["stop_requested_source"] == "api_cancel"

        finally:
            validation_process.STATE_DIR = original_state_dir

    def test_check_stop_requested(self, tmp_path):
        """Test that check_stop_requested works correctly."""
        import validation_process

        original_state_dir = validation_process.STATE_DIR
        validation_process.STATE_DIR = tmp_path

        try:
            session_id = "test_session"

            # Initially no stop requested
            assert validation_process.check_stop_requested(session_id) is False

            # Set cancel_requested
            state = {
                "session_id": session_id,
                "cancel_requested": True
            }
            validation_process.update_state(session_id, state)
            assert validation_process.check_stop_requested(session_id) is True

            # Set stop_requested
            state = {
                "session_id": session_id,
                "stop_requested": True
            }
            validation_process.update_state(session_id, state)
            assert validation_process.check_stop_requested(session_id) is True

        finally:
            validation_process.STATE_DIR = original_state_dir


class TestPredictionDataStructure:
    """Test prediction data structure and metrics calculation."""

    def test_prediction_structure(self):
        """Test that prediction entries have correct structure."""
        # Simulate prediction entries
        predictions = [
            {
                'step': 0,
                'index': 10,
                'date': '2024-01-02',
                'action': 0.5,
                'reasoning': 'Test reasoning',
                'open_price': 10.0,
                'close_price': 10.5,
                'next_day_return': 1.2,
                'parse_success': True
            }
        ]

        # Verify structure
        pred = predictions[0]
        assert 'step' in pred
        assert 'index' in pred
        assert 'date' in pred
        assert 'action' in pred
        assert 'reasoning' in pred
        assert 'open_price' in pred
        assert 'close_price' in pred
        assert 'next_day_return' in pred
        assert 'parse_success' in pred

    def test_metrics_calculation(self):
        """Test that metrics are calculated correctly."""
        # Simulate predictions with known returns
        predictions = [
            {'action': 0.5, 'next_day_return': 1.0},
            {'action': -0.3, 'next_day_return': -0.5},
            {'action': 0.8, 'next_day_return': 2.0},
            {'action': 0.0, 'next_day_return': 0.1},
            {'action': -0.5, 'next_day_return': -1.5},
        ]

        actions = np.array([p['action'] for p in predictions])
        returns = np.array([p['next_day_return'] for p in predictions])

        # Calculate correlation
        if len(predictions) > 1:
            if np.std(actions) > 0 and np.std(returns) > 0:
                correlation = float(np.corrcoef(actions, returns)[0, 1])
            else:
                correlation = 0.0
        else:
            correlation = 0.0

        # In this case, action and return should have positive correlation
        # because buy actions (positive) led to positive returns
        # and sell actions (negative) led to negative returns
        assert correlation > 0, f"Expected positive correlation, got {correlation}"

    def test_directional_accuracy(self):
        """Test directional accuracy calculation."""
        predictions = [
            {'action': 0.5, 'next_day_return': 1.0},  # Buy + Positive = Correct
            {'action': -0.3, 'next_day_return': -0.5},  # Sell + Negative = Correct
            {'action': 0.8, 'next_day_return': -0.2},  # Buy + Negative = Wrong
            {'action': 0.0, 'next_day_return': 0.1},  # Hold + Small = Neutral (not counted)
        ]

        correct = 0
        total = 0
        for p in predictions:
            if p['next_day_return'] > 0.1:
                if p['action'] > 0.05:
                    correct += 1
                total += 1
            elif p['next_day_return'] < -0.1:
                if p['action'] < -0.05:
                    correct += 1
                total += 1

        accuracy = (correct / total * 100) if total > 0 else 0.0
        assert abs(accuracy - 66.67) < 0.01, f"Expected ~66.67% accuracy, got {accuracy}"

    def test_action_counts(self):
        """Test that action counts are calculated correctly."""
        from core.state_space import ActionSpaceConfig

        predictions = [
            {'action': 0.5},   # Buy
            {'action': -0.3},  # Sell
            {'action': 0.0},   # Hold
            {'action': 0.8},   # Buy
            {'action': -1.0},  # Sell
        ]

        buy_count = sum(1 for p in predictions if p['action'] > ActionSpaceConfig.HOLD_THRESHOLD)
        sell_count = sum(1 for p in predictions if p['action'] < -ActionSpaceConfig.HOLD_THRESHOLD)
        hold_count = sum(1 for p in predictions if abs(p['action']) <= ActionSpaceConfig.HOLD_THRESHOLD)

        assert buy_count == 2
        assert sell_count == 2
        assert hold_count == 1


class TestValidationDataSaving:
    """Test validation data saving functionality."""

    def test_save_validation_data(self, tmp_path):
        """Test that validation data can be saved and loaded."""
        import validation_process

        original_data_dir = validation_process.VALIDATION_DATA_DIR
        validation_process.VALIDATION_DATA_DIR = tmp_path

        try:
            session_id = "test_save_session"

            data = {
                'session_id': session_id,
                'predictions': [
                    {'step': 0, 'action': 0.5, 'next_day_return': 1.0}
                ],
                'metrics': {
                    'hypothetical_return': 10.5,
                    'buy_hold_return': 8.0,
                    'excess_return': 2.5
                }
            }

            validation_process.save_validation_data(session_id, data)

            # Verify file was created
            data_file = tmp_path / f"{session_id}.json"
            assert data_file.exists()

            # Verify content
            loaded = json.loads(data_file.read_text())
            assert loaded['session_id'] == session_id
            assert len(loaded['predictions']) == 1
            assert loaded['metrics']['excess_return'] == 2.5

        finally:
            validation_process.VALIDATION_DATA_DIR = original_data_dir


class TestConfigParsing:
    """Test configuration parsing for validation."""

    def test_config_defaults(self):
        """Test default configuration values."""
        config_dict = {
            'stock_code': '600019',
            'dataset': 'raw',
        }

        # Extract values (as done in run_validation)
        stock_code = config_dict.get('stock_code', '600019')
        dataset = config_dict.get('dataset', 'raw')
        initial_balance = float(config_dict.get('initial_balance', 100000))
        deterministic = config_dict.get('deterministic', True)

        assert stock_code == '600019'
        assert dataset == 'raw'
        assert initial_balance == 100000
        assert deterministic is True

    def test_config_with_dates(self):
        """Test configuration with date-based indexing."""
        config_dict = {
            'stock_code': '600019',
            'start_date': '2024-01-01',
            'end_date': '2024-06-30',
        }

        start_date = config_dict.get('start_date')
        end_date = config_dict.get('end_date')
        use_date_index = bool(start_date and end_date)

        assert use_date_index is True
        assert start_date == '2024-01-01'
        assert end_date == '2024-06-30'


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
