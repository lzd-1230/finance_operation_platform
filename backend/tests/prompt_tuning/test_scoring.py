"""
Unit tests for Prompt Tuning scoring module.
"""

import pytest
import sys
import os

# 添加项目根目录到 sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from backend.prompt_tuning.scoring import compute_composite_score, compute_round_averages
from backend.prompt_tuning.models import ScoringWeights, BacktestCaseResult


class TestComputeCompositeScore:
    """Tests for compute_composite_score function."""

    def test_basic_calculation(self):
        """Test basic score calculation."""
        metrics = {
            "total_return": 15.0,  # 15% return
            "max_drawdown": 10.0,  # 10% max drawdown
        }
        buy_hold_return = 12.0  # Buy & hold returned 12%

        weights = ScoringWeights(
            w_excess_return=0.4,
            w_absolute_return=0.3,
            w_max_drawdown=0.3
        )

        score = compute_composite_score(metrics, buy_hold_return, weights)

        # excess = 15 - 12 = 3%
        # score = 0.03 * 0.4 + 0.15 * 0.3 + (1 - 0.1) * 0.3
        #       = 0.012 + 0.045 + 0.27
        #       = 0.327
        expected = (0.03 * 0.4) + (0.15 * 0.3) + (0.9 * 0.3)
        assert abs(score - expected) < 0.0001

    def test_negative_excess_return(self):
        """Test when strategy underperforms buy & hold."""
        metrics = {
            "total_return": 5.0,
            "max_drawdown": 8.0,
        }
        buy_hold_return = 10.0

        weights = ScoringWeights(
            w_excess_return=0.4,
            w_absolute_return=0.3,
            w_max_drawdown=0.3
        )

        score = compute_composite_score(metrics, buy_hold_return, weights)

        # excess = 5 - 10 = -5%
        # score = -0.05 * 0.4 + 0.05 * 0.3 + (1 - 0.08) * 0.3
        #       = -0.02 + 0.015 + 0.276
        expected = (-0.05 * 0.4) + (0.05 * 0.3) + (0.92 * 0.3)
        assert abs(score - expected) < 0.0001

    def test_high_drawdown_penalty(self):
        """Test that high drawdown reduces score."""
        low_dd_metrics = {"total_return": 10.0, "max_drawdown": 5.0}
        high_dd_metrics = {"total_return": 10.0, "max_drawdown": 30.0}
        weights = ScoringWeights(w_excess_return=0.33, w_absolute_return=0.33, w_max_drawdown=0.34)

        low_score = compute_composite_score(low_dd_metrics, 0, weights)
        high_score = compute_composite_score(high_dd_metrics, 0, weights)

        assert low_score > high_score, "Higher drawdown should lower score"

    def test_default_weights(self):
        """Test with default weight values."""
        metrics = {"total_return": 20.0, "max_drawdown": 15.0}
        weights = ScoringWeights()  # Default: 0.4, 0.3, 0.3

        score = compute_composite_score(metrics, 10.0, weights)

        # Should use default weights
        assert 0 < score < 1.0

    def test_zero_returns(self):
        """Test with zero returns."""
        metrics = {"total_return": 0.0, "max_drawdown": 0.0}
        weights = ScoringWeights(w_excess_return=0.4, w_absolute_return=0.3, w_max_drawdown=0.3)

        score = compute_composite_score(metrics, 0.0, weights)

        # score = 0 * 0.4 + 0 * 0.3 + 1.0 * 0.3 = 0.3
        assert abs(score - 0.3) < 0.0001

    def test_missing_metrics_keys(self):
        """Test with missing metrics keys (should use defaults)."""
        metrics = {}
        weights = ScoringWeights(w_excess_return=0.4, w_absolute_return=0.3, w_max_drawdown=0.3)

        score = compute_composite_score(metrics, 0.0, weights)

        # All defaults to 0
        # score = 0 * 0.4 + 0 * 0.3 + 1.0 * 0.3 = 0.3
        assert abs(score - 0.3) < 0.0001


class TestComputeRoundAverages:
    """Tests for compute_round_averages function."""

    def test_empty_results(self):
        """Test with no completed results."""
        case_results = []
        averages = compute_round_averages(case_results)

        assert averages["avg_composite_score"] == 0.0
        assert averages["avg_excess_return"] == 0.0
        assert averages["avg_absolute_return"] == 0.0
        assert averages["avg_max_drawdown"] == 0.0

    def test_all_completed(self):
        """Test averaging with all completed results."""
        case_results = [
            BacktestCaseResult(
                total_return=10.0,
                excess_return=2.0,
                max_drawdown=5.0,
                composite_score=0.5,
                status="completed"
            ),
            BacktestCaseResult(
                total_return=20.0,
                excess_return=5.0,
                max_drawdown=8.0,
                composite_score=0.7,
                status="completed"
            ),
            BacktestCaseResult(
                total_return=15.0,
                excess_return=3.0,
                max_drawdown=6.0,
                composite_score=0.6,
                status="completed"
            ),
        ]

        averages = compute_round_averages(case_results)

        assert abs(averages["avg_composite_score"] - (0.5 + 0.7 + 0.6) / 3) < 0.0001
        assert abs(averages["avg_excess_return"] - (2.0 + 5.0 + 3.0) / 3) < 0.0001
        assert abs(averages["avg_absolute_return"] - (10.0 + 20.0 + 15.0) / 3) < 0.0001
        assert abs(averages["avg_max_drawdown"] - (5.0 + 8.0 + 6.0) / 3) < 0.0001

    def test_mixed_status(self):
        """Test averaging only completed results (ignoring failures)."""
        case_results = [
            BacktestCaseResult(
                total_return=10.0,
                excess_return=2.0,
                max_drawdown=5.0,
                composite_score=0.5,
                status="completed"
            ),
            BacktestCaseResult(
                status="failed",
                error="Some error"
            ),
            BacktestCaseResult(
                total_return=20.0,
                excess_return=5.0,
                max_drawdown=8.0,
                composite_score=0.7,
                status="completed"
            ),
        ]

        averages = compute_round_averages(case_results)

        # Should only average the 2 completed results
        assert abs(averages["avg_composite_score"] - (0.5 + 0.7) / 2) < 0.0001
        assert abs(averages["avg_excess_return"] - (2.0 + 5.0) / 2) < 0.0001


class TestScoringWeights:
    """Tests for ScoringWeights model."""

    def test_default_values(self):
        """Test default weight values."""
        weights = ScoringWeights()

        assert weights.w_excess_return == 0.4
        assert weights.w_absolute_return == 0.3
        assert weights.w_max_drawdown == 0.3

    def test_custom_values(self):
        """Test custom weight values."""
        weights = ScoringWeights(
            w_excess_return=0.5,
            w_absolute_return=0.3,
            w_max_drawdown=0.2
        )

        assert weights.w_excess_return == 0.5
        assert weights.w_absolute_return == 0.3
        assert weights.w_max_drawdown == 0.2

    def test_weight_validation(self):
        """Test that weights are validated to be in [0, 1]."""
        with pytest.raises(ValueError):
            ScoringWeights(w_excess_return=1.5)

        with pytest.raises(ValueError):
            ScoringWeights(w_absolute_return=-0.1)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
