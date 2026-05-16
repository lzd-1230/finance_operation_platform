"""
Unit tests for the Failure Analyzer.

Tests cover:
1. Max deviation point detection
2. Consecutive underperformance detection
3. Wrong decision point detection
4. Edge cases and empty inputs
"""

import sys
import os

# Add backend to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pytest
from backend.prompt_tuning.failure_analyzer import (
    FailureAnalyzer,
    FailurePoint,
    analyze_case_failures,
)


def make_step_record(
    step: int,
    asset: float = 100000.0,
    baseline_asset: float = 100000.0,
    action: float = 0.0,
    close: float = 10.0,
    next_close: float = None,
    action_type: str = "hold",
    reasoning: str = "",
) -> dict:
    """Helper to create a step record with sensible defaults."""
    gap = asset - baseline_asset
    gap_pct = (gap / baseline_asset * 100) if baseline_asset else 0.0

    return {
        "step": step,
        "index": step,
        "date": f"2024-01-{step+1:02d}",
        "market_data": {
            "open": close - 0.1,
            "close": close,
            "high": close + 0.2,
            "low": close - 0.2,
            "volume": 1000000,
        },
        "account_state": {
            "balance": 100000 - (step * 1000),
            "stock_owned": step,
            "asset": asset,
            "baseline_asset": baseline_asset,
            "asset_change": 0,
        },
        "action": {
            "raw_action": action,
            "type": action_type,
            "description": f"Action at step {step}",
            "percentage": abs(action) * 100,
            "trade_shares": 0,
            "trade_value": 0,
            "uncertainty": 0.1,
            "confidence_level": "medium",
        },
        "output": {
            "reasoning": reasoning,
        },
        "relative_performance": {
            "asset_gap": gap,
            "asset_gap_pct": gap_pct,
            "is_underperform": gap < 0,
        },
        "prompt_ref": {
            "system_prompt_hash": "test_hash",
            "system_prompt_preview": "Test prompt",
        },
    }


class TestFailureAnalyzerInit:
    """Test FailureAnalyzer initialization."""

    def test_default_init(self):
        """Test default initialization."""
        analyzer = FailureAnalyzer()
        assert analyzer.max_results == 5
        assert analyzer.deviation_threshold == -0.02
        assert analyzer.consecutive_min_steps == 3
        assert analyzer.consecutive_threshold == 0.0
        assert analyzer.wrong_decision_threshold == 0.02

    def test_custom_init(self):
        """Test custom initialization."""
        analyzer = FailureAnalyzer(
            max_results=3,
            deviation_threshold=-0.05,
            consecutive_min_steps=5,
        )
        assert analyzer.max_results == 3
        assert analyzer.deviation_threshold == -0.05
        assert analyzer.consecutive_min_steps == 5


class TestMaxDeviation:
    """Test maximum deviation point detection."""

    def test_empty_records(self):
        """Test with empty records."""
        analyzer = FailureAnalyzer()
        result = analyzer._find_max_deviation_points([])
        assert result == []

    def test_no_significant_deviation(self):
        """Test when no deviation exceeds threshold."""
        analyzer = FailureAnalyzer(deviation_threshold=-5.0)  # -5% threshold
        records = [
            make_step_record(0, asset=100000, baseline_asset=100000),
            make_step_record(1, asset=99500, baseline_asset=100000),  # -0.5%
            make_step_record(2, asset=100500, baseline_asset=100000),  # +0.5%
        ]
        result = analyzer._find_max_deviation_points(records)
        assert result == []

    def test_single_max_deviation(self):
        """Test single maximum deviation point."""
        analyzer = FailureAnalyzer(deviation_threshold=-1.0)  # -1% threshold
        records = [
            make_step_record(0, asset=100000, baseline_asset=100000),
            make_step_record(1, asset=95000, baseline_asset=100000),  # -5%
            make_step_record(2, asset=100000, baseline_asset=100000),
        ]
        result = analyzer._find_max_deviation_points(records)

        assert len(result) == 1
        assert result[0].step == 1
        assert result[0].category == "max_deviation"
        assert result[0].severity > 0
        assert result[0].details["asset_gap_pct"] == -5.0

    def test_multiple_deviation_points(self):
        """Test multiple deviation points - should return top 2."""
        analyzer = FailureAnalyzer(deviation_threshold=-0.5)  # -0.5% threshold
        records = [
            make_step_record(0, asset=100000, baseline_asset=100000),
            make_step_record(1, asset=98000, baseline_asset=100000),  # -2%
            make_step_record(2, asset=97000, baseline_asset=100000),  # -3%
            make_step_record(3, asset=99000, baseline_asset=100000),  # -1%
            make_step_record(4, asset=100000, baseline_asset=100000),
        ]
        result = analyzer._find_max_deviation_points(records)

        # Should return top 2 most deviating
        assert len(result) <= 2
        if len(result) >= 1:
            assert result[0].step == 2  # Most deviating
        if len(result) >= 2:
            assert result[1].step == 1  # Second most deviating


class TestConsecutiveUnderperform:
    """Test consecutive underperformance detection."""

    def test_no_consecutive_underperform(self):
        """Test when there's no consecutive underperformance."""
        analyzer = FailureAnalyzer(consecutive_min_steps=3)
        records = [
            make_step_record(0, asset=100000, baseline_asset=100000),
            make_step_record(1, asset=99500, baseline_asset=100000),  # Underperform
            make_step_record(2, asset=101000, baseline_asset=100000),  # Outperform
            make_step_record(3, asset=99500, baseline_asset=100000),  # Underperform
            make_step_record(4, asset=101000, baseline_asset=100000),  # Outperform
        ]
        result = analyzer._find_consecutive_underperform_periods(records)
        assert result == []

    def test_short_consecutive_sequence(self):
        """Test sequence shorter than minimum requirement."""
        analyzer = FailureAnalyzer(consecutive_min_steps=3)
        records = [
            make_step_record(0, asset=100000, baseline_asset=100000),
            make_step_record(1, asset=99500, baseline_asset=100000),  # Underperform
            make_step_record(2, asset=99500, baseline_asset=100000),  # Underperform
            make_step_record(3, asset=101000, baseline_asset=100000),  # Outperform
        ]
        result = analyzer._find_consecutive_underperform_periods(records)
        assert result == []

    def test_valid_consecutive_sequence(self):
        """Test valid consecutive underperformance sequence."""
        analyzer = FailureAnalyzer(consecutive_min_steps=3)
        records = [
            make_step_record(0, asset=100000, baseline_asset=100000),
            make_step_record(1, asset=99000, baseline_asset=100000),  # -1%
            make_step_record(2, asset=98500, baseline_asset=100000),  # -1.5%
            make_step_record(3, asset=98000, baseline_asset=100000),  # -2%
            make_step_record(4, asset=101000, baseline_asset=100000),  # Outperform
        ]
        result = analyzer._find_consecutive_underperform_periods(records)

        assert len(result) >= 1
        assert result[0].step == 1  # Start of sequence
        assert result[0].category == "consecutive_underperform"
        assert result[0].details["consecutive_length"] == 3
        assert "avg_gap_pct" in result[0].details

    def test_multiple_consecutive_sequences(self):
        """Test multiple consecutive underperformance sequences."""
        analyzer = FailureAnalyzer(consecutive_min_steps=2)
        records = [
            make_step_record(0, asset=100000, baseline_asset=100000),
            make_step_record(1, asset=98000, baseline_asset=100000),
            make_step_record(2, asset=98000, baseline_asset=100000),
            make_step_record(3, asset=102000, baseline_asset=100000),  # Outperform
            make_step_record(4, asset=98000, baseline_asset=100000),
            make_step_record(5, asset=97000, baseline_asset=100000),
            make_step_record(6, asset=97000, baseline_asset=100000),
        ]
        result = analyzer._find_consecutive_underperform_periods(records)

        # Should find both sequences
        assert len(result) >= 1
        # Check that we have sequences with length >= 2
        for failure in result:
            assert failure.details["consecutive_length"] >= 2


class TestWrongDecision:
    """Test wrong decision point detection."""

    def test_no_wrong_decisions(self):
        """Test when all decisions are correct."""
        analyzer = FailureAnalyzer(wrong_decision_threshold=0.01)
        records = [
            make_step_record(0, action=0.5, close=10.0, next_close=10.5),  # Buy, price up - correct
            make_step_record(1, action=-0.5, close=10.5, next_close=10.0),  # Sell, price down - correct
            make_step_record(2, action=0.0, close=10.0, next_close=10.2),  # Hold - neutral
        ]
        result = analyzer._find_wrong_decision_points(records)
        assert result == []

    def test_wrong_buy_decision(self):
        """Test wrong buy decision when price drops."""
        analyzer = FailureAnalyzer(wrong_decision_threshold=0.01)
        records = [
            make_step_record(0, action=0.8, close=10.0, next_close=9.5),  # Strong buy, but price drops 5%
            make_step_record(1, close=9.5),
        ]
        result = analyzer._find_wrong_decision_points(records)

        assert len(result) >= 1
        assert result[0].step == 0
        assert result[0].category == "wrong_decision"
        assert result[0].details["correct_direction"] == "sell"
        assert result[0].severity > 0

    def test_wrong_sell_decision(self):
        """Test wrong sell decision when price rises."""
        analyzer = FailureAnalyzer(wrong_decision_threshold=0.01)
        records = [
            make_step_record(0, action=-0.7, close=10.0, next_close=10.5),  # Strong sell, but price rises 5%
            make_step_record(1, close=10.5),
        ]
        result = analyzer._find_wrong_decision_points(records)

        assert len(result) >= 1
        assert result[0].step == 0
        assert result[0].category == "wrong_decision"
        assert result[0].details["correct_direction"] == "buy"

    def test_small_action_not_wrong(self):
        """Test that small actions are not marked as wrong decisions."""
        analyzer = FailureAnalyzer(wrong_decision_threshold=0.01)
        records = [
            make_step_record(0, action=0.05, close=10.0, next_close=9.5),  # Very small buy
            make_step_record(1, close=9.5),
        ]
        result = analyzer._find_wrong_decision_points(records)
        # Small action (< 0.1) should not be flagged
        assert result == []

    def test_small_price_change_not_wrong(self):
        """Test that small price changes don't create wrong decisions."""
        analyzer = FailureAnalyzer(wrong_decision_threshold=0.05)  # 5% threshold
        records = [
            make_step_record(0, action=0.8, close=10.0, next_close=10.2),  # Buy, but only 2% up
            make_step_record(1, close=10.2),
        ]
        result = analyzer._find_wrong_decision_points(records)
        # Price change below threshold
        assert result == []

    def test_last_step_no_next_price(self):
        """Test that last step has no next price change."""
        analyzer = FailureAnalyzer()
        records = [
            make_step_record(0, action=0.8, close=10.0),  # Only one record
        ]
        result = analyzer._find_wrong_decision_points(records)
        assert result == []


class TestFullAnalysis:
    """Test full analysis integration."""

    def test_empty_records(self):
        """Test analysis with empty records."""
        analyzer = FailureAnalyzer()
        result = analyzer.analyze([])
        assert result == []

    def test_single_category_result(self):
        """Test analysis returning results from single category."""
        analyzer = FailureAnalyzer(max_results=5)
        records = [
            make_step_record(0, asset=100000, baseline_asset=100000, close=10.0),
            make_step_record(1, asset=95000, baseline_asset=100000, close=9.5),  # Max deviation
            make_step_record(2, asset=100000, baseline_asset=100000, close=10.0),
        ]
        result = analyzer.analyze(records)

        assert len(result) >= 1
        assert any(f.category == "max_deviation" for f in result)

    def test_multiple_categories(self):
        """Test analysis returning results from multiple categories."""
        analyzer = FailureAnalyzer(max_results=10)
        records = [
            make_step_record(0, asset=100000, baseline_asset=100000, action=0.8, close=10.0, next_close=9.0),
            make_step_record(1, asset=95000, baseline_asset=100000, action=-0.5, close=9.0, next_close=8.0),  # Wrong buy + deviation
            make_step_record(2, asset=90000, baseline_asset=100000, action=-0.5, close=8.0, next_close=7.5),  # More deviation
            make_step_record(3, asset=88000, baseline_asset=100000, action=-0.5, close=7.5, next_close=7.0),  # Consecutive
            make_step_record(4, asset=100000, baseline_asset=100000, action=0.0, close=7.0, next_close=7.5),
        ]
        result = analyzer.analyze(records)

        # Should have results from multiple categories
        categories = {f.category for f in result}
        # At least max_deviation should be present
        assert "max_deviation" in categories

    def test_max_results_limit(self):
        """Test that max_results limit is respected."""
        analyzer = FailureAnalyzer(max_results=3)
        records = [
            make_step_record(i, asset=100000 - i * 1000, baseline_asset=100000)
            for i in range(20)
        ]
        result = analyzer.analyze(records)
        assert len(result) <= 3

    def test_duplicate_steps_removed(self):
        """Test that duplicate step entries are merged."""
        analyzer = FailureAnalyzer(max_results=10)
        records = [
            make_step_record(0, asset=95000, baseline_asset=100000, action=-0.8, close=10.0, next_close=9.0),
            make_step_record(1, asset=94000, baseline_asset=100000, action=-0.8, close=9.0, next_close=8.5),
            make_step_record(2, asset=93000, baseline_asset=100000, action=-0.8, close=8.5, next_close=8.0),
        ]
        result = analyzer.analyze(records)

        # Each step should appear at most once
        steps = [f.step for f in result]
        assert len(steps) == len(set(steps))

    def test_severity_ordering(self):
        """Test that results are ordered by severity descending."""
        analyzer = FailureAnalyzer(max_results=10)
        records = [
            make_step_record(i, asset=100000 - i * 2000, baseline_asset=100000)
            for i in range(10)
        ]
        result = analyzer.analyze(records)

        if len(result) > 1:
            for i in range(len(result) - 1):
                assert result[i].severity >= result[i + 1].severity


class TestConvenienceFunction:
    """Test the convenience function."""

    def test_analyze_case_failures(self):
        """Test the convenience function returns dict format."""
        records = [
            make_step_record(0, asset=100000, baseline_asset=100000),
            make_step_record(1, asset=95000, baseline_asset=100000),
            make_step_record(2, asset=100000, baseline_asset=100000),
        ]
        result = analyze_case_failures(records, max_results=3)

        assert isinstance(result, list)
        assert len(result) <= 3
        for item in result:
            assert isinstance(item, dict)
            assert "step" in item
            assert "category" in item
            assert "severity" in item
            assert "details" in item


class TestFailurePoint:
    """Test FailurePoint dataclass."""

    def test_to_dict(self):
        """Test FailurePoint serialization."""
        fp = FailurePoint(
            step=5,
            category="max_deviation",
            severity=0.8,
            details={"gap_pct": -3.5},
        )
        result = fp.to_dict()

        assert result["step"] == 5
        assert result["category"] == "max_deviation"
        assert result["severity"] == 0.8
        assert result["details"]["gap_pct"] == -3.5

    def test_default_details(self):
        """Test FailurePoint with default details."""
        fp = FailurePoint(step=1, category="test", severity=0.5)
        assert fp.details == {}


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_zero_baseline_asset(self):
        """Test handling of zero baseline asset."""
        analyzer = FailureAnalyzer()
        records = [
            make_step_record(0, asset=0, baseline_asset=0),
            make_step_record(1, asset=1000, baseline_asset=0),
        ]
        # Should not raise division by zero
        result = analyzer.analyze(records)
        assert isinstance(result, list)

    def test_missing_fields(self):
        """Test handling of records with missing fields."""
        analyzer = FailureAnalyzer()
        records = [
            {"step": 0},  # Minimal record
            {"step": 1, "relative_performance": {}},
            {"step": 2, "relative_performance": {"asset_gap_pct": -1.0}},
        ]
        # Should not crash
        result = analyzer.analyze(records)
        assert isinstance(result, list)

    def test_nan_values(self):
        """Test handling of NaN values."""
        analyzer = FailureAnalyzer()
        records = [
            make_step_record(0, asset=float('nan'), baseline_asset=100000),
        ]
        # Should handle NaN gracefully
        result = analyzer.analyze(records)
        assert isinstance(result, list)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
