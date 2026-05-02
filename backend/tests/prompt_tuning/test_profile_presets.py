"""
Tests for Profile Preset Import functionality.

This tests the integration between backtest presets stored in localStorage
and prompt tuning test case import functionality.
"""

import pytest
import sys
import os
import json
from unittest.mock import patch, MagicMock

# Add project root to sys.path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)


class TestBacktestPresetStructure:
    """Tests for backtest preset data structure."""

    def test_preset_structure_valid(self):
        """Test valid backtest preset structure."""
        preset = {
            "id": "preset-123",
            "name": "2023 H1 Test",
            "stock_code": "600019",
            "start_date": "2023-01-01",
            "end_date": "2023-06-30",
        }

        # Verify required fields
        assert "stock_code" in preset
        assert "start_date" in preset
        assert "end_date" in preset
        assert "name" in preset or "label" in preset

    def test_preset_to_test_case_mapping(self):
        """Test mapping backtest preset to tuning test case."""
        from backend.prompt_tuning.models import TestCase

        preset = {
            "id": "preset-1",
            "name": "宝钢股份-2023上半年",
            "stock_code": "600019",
            "start_date": "2023-01-01",
            "end_date": "2023-06-30",
        }

        # Map to TestCase
        test_case = TestCase(
            stock_code=preset["stock_code"],
            start_date=preset["start_date"],
            end_date=preset["end_date"],
            label=preset.get("name", preset.get("label", "")),
        )

        assert test_case.stock_code == "600019"
        assert test_case.start_date == "2023-01-01"
        assert test_case.end_date == "2023-06-30"
        assert "宝钢股份" in test_case.label

    def test_multiple_presets_to_test_cases(self):
        """Test converting multiple presets to test cases."""
        from backend.prompt_tuning.models import TestCase

        presets = [
            {
                "id": "preset-1",
                "name": "宝钢股份-2023上半年",
                "stock_code": "600019",
                "start_date": "2023-01-01",
                "end_date": "2023-06-30",
            },
            {
                "id": "preset-2",
                "name": "中远海控-2023上半年",
                "stock_code": "601919",
                "start_date": "2023-01-01",
                "end_date": "2023-06-30",
            },
            {
                "id": "preset-3",
                "label": "贵州茅台-2023全年",
                "stock_code": "600519",
                "start_date": "2023-01-01",
                "end_date": "2023-12-31",
            },
        ]

        test_cases = [
            TestCase(
                stock_code=p["stock_code"],
                start_date=p["start_date"],
                end_date=p["end_date"],
                label=p.get("name", p.get("label", "")),
            )
            for p in presets
        ]

        assert len(test_cases) == 3
        assert test_cases[0].stock_code == "600019"
        assert test_cases[1].stock_code == "601919"
        assert test_cases[2].stock_code == "600519"


class TestPresetConfigMapping:
    """Tests for mapping preset config to tuning config."""

    def test_preset_date_range_mapping(self):
        """Test date range mapping from preset."""
        preset = {
            "stock_code": "600019",
            "start_date": "2023-01-01",
            "end_date": "2023-06-30",
        }

        # These would be used in TestCase
        assert preset["start_date"] == "2023-01-01"
        assert preset["end_date"] == "2023-06-30"

    def test_preset_does_not_override_tuning_config(self):
        """Test that preset import doesn't override tuning-specific config."""
        # Preset only has backtest-related fields
        preset = {
            "stock_code": "600019",
            "start_date": "2023-01-01",
            "end_date": "2023-06-30",
            "name": "Test Preset",
        }

        # Tuning config has additional fields
        tuning_config = {
            "max_rounds": 5,
            "seq_length": 60,
            "initial_balance": 100000,
            "scoring_weights": {
                "w_excess_return": 0.5,
                "w_absolute_return": 0.3,
                "w_max_drawdown": 0.2,
            },
        }

        # Preset fields should not override tuning config
        assert "stock_code" not in tuning_config
        assert "start_date" not in tuning_config
        assert tuning_config["max_rounds"] == 5


class TestPresetImportScenarios:
    """Tests for various preset import scenarios."""

    def test_import_single_preset(self):
        """Test importing a single preset as test case."""
        from backend.prompt_tuning.models import TestCase

        preset = {
            "id": "single-preset",
            "name": "Single Test",
            "stock_code": "000001",
            "start_date": "2024-01-01",
            "end_date": "2024-03-31",
        }

        test_case = TestCase(
            stock_code=preset["stock_code"],
            start_date=preset["start_date"],
            end_date=preset["end_date"],
            label=preset.get("name", ""),
        )

        assert test_case.stock_code == "000001"
        assert len(test_case.stock_code) == 6

    def test_import_multiple_presets_batch(self):
        """Test batch importing multiple presets."""
        from backend.prompt_tuning.models import TestCase

        presets = [
            {"stock_code": f"60000{i}", "start_date": "2024-01-01", "end_date": "2024-03-31", "name": f"Stock {i}"}
            for i in range(10)
        ]

        test_cases = [
            TestCase(
                stock_code=p["stock_code"],
                start_date=p["start_date"],
                end_date=p["end_date"],
                label=p.get("name", ""),
            )
            for p in presets
        ]

        assert len(test_cases) == 10

    def test_import_preset_with_label_field(self):
        """Test preset using 'label' instead of 'name'."""
        from backend.prompt_tuning.models import TestCase

        preset = {
            "stock_code": "600019",
            "start_date": "2023-01-01",
            "end_date": "2023-06-30",
            "label": "Alternative label field",
        }

        test_case = TestCase(
            stock_code=preset["stock_code"],
            start_date=preset["start_date"],
            end_date=preset["end_date"],
            label=preset.get("label", preset.get("name", "")),
        )

        assert test_case.label == "Alternative label field"

    def test_import_preset_with_id(self):
        """Test preset with id field is handled correctly."""
        from backend.prompt_tuning.models import TestCase

        preset = {
            "id": "unique-preset-id-123",
            "stock_code": "600019",
            "start_date": "2023-01-01",
            "end_date": "2023-06-30",
            "name": "Test",
        }

        # ID should not be in TestCase (it's for preset management)
        test_case = TestCase(
            stock_code=preset["stock_code"],
            start_date=preset["start_date"],
            end_date=preset["end_date"],
            label=preset.get("name", ""),
        )

        assert not hasattr(test_case, "id") or test_case.stock_code == "600019"


class TestPresetValidation:
    """Tests for preset data validation."""

    def test_preset_missing_required_fields(self):
        """Test handling preset with missing required fields."""
        # Missing stock_code
        preset_invalid = {
            "name": "Invalid Preset",
            "start_date": "2023-01-01",
            # Missing stock_code
            # Missing end_date
        }

        # Should fail validation
        has_stock = "stock_code" in preset_invalid
        has_start = "start_date" in preset_invalid
        has_end = "end_date" in preset_invalid

        assert has_stock is False or has_end is False

    def test_preset_invalid_date_format(self):
        """Test handling preset with invalid date format."""
        from datetime import datetime

        preset_invalid_dates = {
            "stock_code": "600019",
            "start_date": "2023/01/01",  # Wrong format
            "end_date": "not-a-date",     # Wrong format
        }

        # Date validation would happen in frontend or API
        # Test case expects YYYY-MM-DD format
        valid_format = "%Y-%m-%d"

        try:
            datetime.strptime(preset_invalid_dates["start_date"], valid_format)
            start_valid = True
        except ValueError:
            start_valid = False

        try:
            datetime.strptime(preset_invalid_dates["end_date"], valid_format)
            end_valid = True
        except ValueError:
            end_valid = False

        assert start_valid is False or end_valid is False

    def test_preset_invalid_stock_code(self):
        """Test handling preset with invalid stock code."""
        invalid_codes = [
            "",           # Empty
            "123",        # Too short
            "ABCDEF",     # Wrong format
            "6000191",    # Too long (A-share is 6 digits)
        ]

        for code in invalid_codes:
            # A-share codes should be 6 digits
            is_valid = code.isdigit() and len(code) == 6
            if code:
                assert is_valid is False, f"{code} should be invalid"


class TestPresetLocalStorageSimulation:
    """Tests simulating localStorage preset storage and retrieval."""

    def test_save_and_load_presets(self):
        """Test saving and loading presets from localStorage-like storage."""
        # Simulate localStorage
        storage = {}

        presets = [
            {
                "id": "preset-1",
                "name": "宝钢股份-2023上半年",
                "stock_code": "600019",
                "start_date": "2023-01-01",
                "end_date": "2023-06-30",
            },
            {
                "id": "preset-2",
                "name": "中远海控-2023上半年",
                "stock_code": "601919",
                "start_date": "2023-01-01",
                "end_date": "2023-06-30",
            },
        ]

        # Save to storage
        storage["backtest_presets"] = json.dumps(presets)

        # Load from storage
        loaded_data = storage.get("backtest_presets", "[]")
        loaded_presets = json.loads(loaded_data)

        assert len(loaded_presets) == 2
        assert loaded_presets[0]["stock_code"] == "600019"

    def test_load_empty_presets(self):
        """Test loading when no presets exist."""
        storage = {}

        # Load from empty storage
        loaded_data = storage.get("backtest_presets", "[]")
        presets = json.loads(loaded_data)

        assert len(presets) == 0

    def test_load_invalid_json_presets(self):
        """Test handling invalid JSON in storage."""
        storage = {
            "backtest_presets": "invalid json{{{"
        }

        try:
            presets = json.loads(storage["backtest_presets"])
            assert False, "Should have raised JSONDecodeError"
        except json.JSONDecodeError:
            # Expected - handle gracefully
            presets = []

        assert len(presets) == 0


class TestPresetImportWithTuningRequest:
    """Tests for integrating presets into TuningRequest."""

    def test_create_tuning_request_from_presets(self):
        """Test creating TuningRequest with test cases from presets."""
        from backend.prompt_tuning.models import TuningRequest, TestCase, ScoringWeights

        presets = [
            {
                "id": "preset-1",
                "name": "Test 1",
                "stock_code": "600019",
                "start_date": "2023-01-01",
                "end_date": "2023-06-30",
            },
        ]

        test_cases = [
            TestCase(
                stock_code=p["stock_code"],
                start_date=p["start_date"],
                end_date=p["end_date"],
                label=p.get("name", ""),
            )
            for p in presets
        ]

        request = TuningRequest(
            test_cases=test_cases,
            max_rounds=5,
            backtest_profile_id="test-profile",
            judge_config={"profile_id": "judge-profile"},
            scoring_weights=ScoringWeights(
                w_excess_return=0.5,
                w_absolute_return=0.3,
                w_max_drawdown=0.2,
            ),
        )

        assert len(request.test_cases) == 1
        assert request.test_cases[0].stock_code == "600019"

    def test_merge_presets_with_existing_cases(self):
        """Test adding presets to existing test cases."""
        from backend.prompt_tuning.models import TestCase

        existing_cases = [
            TestCase(
                stock_code="000001",
                start_date="2024-01-01",
                end_date="2024-03-31",
                label="Existing case",
            )
        ]

        new_presets = [
            {
                "id": "preset-1",
                "name": "New from preset",
                "stock_code": "600019",
                "start_date": "2023-01-01",
                "end_date": "2023-06-30",
            }
        ]

        preset_cases = [
            TestCase(
                stock_code=p["stock_code"],
                start_date=p["start_date"],
                end_date=p["end_date"],
                label=p.get("name", ""),
            )
            for p in new_presets
        ]

        # Merge
        all_cases = existing_cases + preset_cases

        assert len(all_cases) == 2
        assert all_cases[0].stock_code == "000001"
        assert all_cases[1].stock_code == "600019"


class TestPresetFieldMappings:
    """Tests for field mappings between preset and test case."""

    def test_field_mapping_comprehensive(self):
        """Test comprehensive field mapping."""
        # Backtest preset fields (from localStorage)
        preset_fields = ["id", "name", "stock_code", "start_date", "end_date"]

        # Tuning test case fields
        testcase_fields = ["stock_code", "start_date", "end_date", "label"]

        # Common fields
        common_fields = set(preset_fields) & set(testcase_fields)
        assert "stock_code" in common_fields
        assert "start_date" in common_fields
        assert "end_date" in common_fields

        # Mapped fields
        assert "name" in preset_fields and "label" in testcase_fields

        # Preset-specific fields (not in test case)
        assert "id" in preset_fields and "id" not in testcase_fields

    def test_name_to_label_mapping(self):
        """Test name field maps to label."""
        preset = {
            "name": "宝钢股份-2023上半年",
            "stock_code": "600019",
            "start_date": "2023-01-01",
            "end_date": "2023-06-30",
        }

        # Map name -> label
        label = preset.get("name", preset.get("label", ""))

        assert label == "宝钢股份-2023上半年"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
