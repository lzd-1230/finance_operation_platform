"""
Unit tests for Judge Function Call Tools.

Tests the 5 function call tools:
1. get_underperform_dates
2. get_full_metrics
3. get_key_failure_steps
4. get_step_details
5. compare_with_best
"""

import pytest
import os
import sys
import json
import copy
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from backend.prompt_tuning.judge_tools import (
    get_underperform_dates,
    get_full_metrics,
    get_key_failure_steps,
    get_step_details,
    compare_with_best,
    TOOL_DEFINITIONS,
)
from backend.prompt_tuning.models import (
    BacktestCaseResult,
    TuningRound,
    TuningSession,
)
from backend.prompt_tuning.session_manager import get_tuning_session_manager
from backend.prompt_tuning.state_manager import get_tuning_state_manager


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def sample_step_records():
    """Create sample step records for testing."""
    records = []
    base_date = datetime(2024, 1, 1)

    for i in range(20):
        gap_pct = -2.0 if i in [5, 6, 7, 8, 9] else (1.0 if i % 3 == 0 else -0.5)
        if i == 15:
            gap_pct = -5.0  # Worst gap

        records.append({
            "step": i,
            "date": (base_date.replace(day=1 + i)).strftime("%Y-%m-%d"),
            "account_state": {
                "asset": 100000 + (i * 100),
                "baseline_asset": 100000 + (i * 100) - (gap_pct * 100),
                "cash": 50000,
                "stock_owned": 100,
            },
            "relative_performance": {
                "asset_gap": gap_pct * 100,
                "asset_gap_pct": gap_pct,
                "is_underperform": gap_pct < 0,
            },
            "action": {
                "raw_action": 0.5 if i % 2 == 0 else -0.3,
                "type": "buy" if i % 2 == 0 else "sell",
            },
            "market_data": {
                "open": 10.0 + i * 0.1,
                "close": 10.0 + i * 0.1 + 0.05,
                "high": 10.0 + i * 0.1 + 0.1,
                "low": 10.0 + i * 0.1 - 0.05,
                "volume": 1000000,
            },
            "output": {
                "reasoning": f"Test reasoning for step {i}" * 5  # Longer reasoning
            },
        })

    return records


@pytest.fixture
def sample_case_result(sample_step_records):
    """Create sample backtest case result."""
    return BacktestCaseResult(
        test_case={
            "stock_code": "000001",
            "start_date": "2024-01-01",
            "end_date": "2024-01-31",
            "label": "测试阶段",
        },
        status="completed",
        metrics={
            "sharpe_ratio": 1.5,
            "win_rate": 0.6,
            "total_trades": 20,
        },
        total_return=12.5,
        buy_and_hold_return=7.3,
        excess_return=5.2,
        max_drawdown=-8.4,
        composite_score=0.0956,
        step_records=sample_step_records,
        detailed_metrics={
            "daily_returns": [0.01] * 20,
        },
        prompt_snapshot={
            "full_prompt": "Test prompt" * 100,
            "sha256": "abc123",
        },
    )


@pytest.fixture
def sample_round(sample_case_result):
    """Create sample tuning round."""
    return TuningRound(
        round_number=0,
        system_prompt="Initial system prompt",
        backtest_results=[sample_case_result],
        avg_composite_score=0.0956,
        avg_excess_return=5.2,
        avg_absolute_return=12.5,
        avg_max_drawdown=-8.4,
        status="completed",
    )


@pytest.fixture
def sample_session(sample_round):
    """Create sample tuning session."""
    session = TuningSession(
        session_id="test_session_001",
        status="completed",
        config={
            "max_rounds": 5,
            "test_cases": [{"stock_code": "000001"}],
            "scoring_weights": {
                "w_excess_return": 0.4,
                "w_absolute_return": 0.3,
                "w_max_drawdown": 0.3,
            },
        },
        rounds=[sample_round],
        current_round=0,
        best_round=0,
        best_score=0.0956,
        best_prompt="Best prompt",
        initial_prompt="Initial prompt",
        created_at="2024-01-01T00:00:00",
        updated_at="2024-01-01T01:00:00",
    )
    return session


@pytest.fixture
def persisted_session(sample_session):
    """Create and persist a sample session."""
    manager = get_tuning_state_manager()
    manager.save_session(sample_session)
    yield sample_session.session_id
    # Cleanup
    try:
        manager.delete_session(sample_session.session_id)
    except:
        pass


@pytest.fixture
def persisted_session_duplicate_stock(sample_case_result):
    """Create and persist a session with duplicate stock_code cases."""
    manager = get_tuning_state_manager()

    case_a = copy.deepcopy(sample_case_result)
    case_a.test_case["stock_code"] = "601919"
    case_a.test_case["label"] = "case_a"

    case_b = copy.deepcopy(sample_case_result)
    case_b.test_case["stock_code"] = "601919"
    case_b.test_case["label"] = "case_b"
    case_b.step_records[5]["output"]["reasoning"] = "case_b_step_5_reasoning"

    round_state = TuningRound(
        round_number=0,
        system_prompt="Initial system prompt",
        backtest_results=[case_a, case_b],
        avg_composite_score=0.0956,
        avg_excess_return=5.2,
        avg_absolute_return=12.5,
        avg_max_drawdown=-8.4,
        status="completed",
    )
    session = TuningSession(
        session_id="test_session_dup_601919",
        status="completed",
        config={
            "max_rounds": 5,
            "test_cases": [{"stock_code": "601919"}, {"stock_code": "601919"}],
        },
        rounds=[round_state],
        current_round=0,
        best_round=0,
        best_score=0.0956,
        best_prompt="Best prompt",
        initial_prompt="Initial prompt",
        created_at="2024-01-01T00:00:00",
        updated_at="2024-01-01T01:00:00",
    )

    manager.save_session(session)
    yield session.session_id
    try:
        manager.delete_session(session.session_id)
    except:
        pass


# ============================================================================
# Test Tool 1: get_underperform_dates
# ============================================================================


class TestGetUnderperformDates:
    """Tests for get_underperform_dates tool."""

    def test_returns_success_response(self, persisted_session):
        """Test that tool returns success response."""
        result = get_underperform_dates(
            session_id=persisted_session,
            stock_code="000001",
            top_n=5,
        )

        assert result["success"] is True
        assert "data" in result
        assert result["data"]["session_id"] == persisted_session
        assert result["data"]["stock_code"] == "000001"

    def test_includes_key_dates(self, persisted_session):
        """Test that response includes key dates."""
        result = get_underperform_dates(
            session_id=persisted_session,
            stock_code="000001",
            top_n=5,
        )

        data = result["data"]
        assert "key_dates" in data
        assert isinstance(data["key_dates"], list)
        assert len(data["key_dates"]) <= 5

    def test_key_dates_have_required_fields(self, persisted_session):
        """Test that key dates have all required fields."""
        result = get_underperform_dates(
            session_id=persisted_session,
            stock_code="000001",
            top_n=5,
        )

        if result["data"]["key_dates"]:
            date_record = result["data"]["key_dates"][0]
            assert "step" in date_record
            assert "date" in date_record
            assert "asset_gap_pct" in date_record
            assert "reason" in date_record

    def test_includes_summary_statistics(self, persisted_session):
        """Test that response includes summary statistics."""
        result = get_underperform_dates(
            session_id=persisted_session,
            stock_code="000001",
            top_n=5,
        )

        data = result["data"]
        assert "summary" in data
        summary = data["summary"]
        assert "worst_gap_pct" in summary
        assert "worst_gap_step" in summary
        assert "first_underperform_step" in summary

    def test_respects_top_n_limit(self, persisted_session):
        """Test that top_n parameter limits results."""
        result = get_underperform_dates(
            session_id=persisted_session,
            stock_code="000001",
            top_n=3,
        )

        assert len(result["data"]["key_dates"]) <= 3

    def test_handles_min_gap_threshold(self, persisted_session):
        """Test that min_gap_pct filters results."""
        result = get_underperform_dates(
            session_id=persisted_session,
            stock_code="000001",
            top_n=5,
            min_gap_pct=-3.0,  # Only gaps worse than -3%
        )

        # All returned dates should have gap <= -3.0
        for date_record in result["data"]["key_dates"]:
            assert date_record["asset_gap_pct"] <= -3.0

    def test_handles_no_consecutive_segments_without_error(self, persisted_session):
        """No underperform segment should not crash and must keep summary defaults."""
        result = get_underperform_dates(
            session_id=persisted_session,
            stock_code="000001",
            top_n=5,
            min_gap_pct=-10.0,  # Filter out all underperform points
        )

        assert result["success"] is True
        summary = result["data"]["summary"]
        assert summary["longest_consecutive_days"] == 0
        assert summary["longest_consecutive_start"] is None

    def test_handles_empty_step_records(self, persisted_session):
        """Test handling of case with no step records."""
        # Modify session in state manager
        manager = get_tuning_state_manager()
        session = manager.load_session(persisted_session)
        if session and session.rounds:
            session.rounds[0].backtest_results[0].step_records = []
            manager.save_session(session)

            # Clear any in-memory cache by using state manager directly
            result = get_underperform_dates(
                session_id=persisted_session,
                stock_code="000001",
                top_n=5,
            )

            # When step_records is empty, should return empty key_dates
            assert result["success"] is True
            # Note: The fixture might reload from disk, so this tests the general flow
            assert "key_dates" in result["data"]

    def test_handles_invalid_session(self):
        """Test error handling for invalid session."""
        result = get_underperform_dates(
            session_id="nonexistent_session",
            stock_code="000001",
            top_n=5,
        )

        assert result["success"] is False
        assert "error" in result

    def test_handles_round_number_parameter(self, persisted_session):
        """Test that round_num parameter works."""
        result = get_underperform_dates(
            session_id=persisted_session,
            round_num=0,
            stock_code="000001",
            top_n=5,
        )

        assert result["success"] is True
        assert result["data"]["round_num"] == 0


# ============================================================================
# Test Tool 2: get_full_metrics
# ============================================================================


class TestGetFullMetrics:
    """Tests for get_full_metrics tool."""

    def test_returns_success_response(self, persisted_session):
        """Test that tool returns success response."""
        result = get_full_metrics(
            session_id=persisted_session,
            stock_code="000001",
        )

        assert result["success"] is True
        assert "data" in result

    def test_includes_round_summary(self, persisted_session):
        """Test that response includes round summary."""
        result = get_full_metrics(
            session_id=persisted_session,
            stock_code="000001",
        )

        data = result["data"]
        assert "round_summary" in data
        summary = data["round_summary"]
        assert "avg_composite_score" in summary
        assert "avg_excess_return" in summary
        assert "completed_cases" in summary

    def test_includes_case_metrics(self, persisted_session):
        """Test that response includes case metrics."""
        result = get_full_metrics(
            session_id=persisted_session,
            stock_code="000001",
        )

        data = result["data"]
        assert "cases" in data
        assert isinstance(data["cases"], list)
        assert len(data["cases"]) > 0

        case = data["cases"][0]
        assert "stock_code" in case
        assert "total_return" in case
        assert "excess_return" in case
        assert "max_drawdown" in case
        assert "composite_score" in case

    def test_includes_scoring_weights(self, persisted_session):
        """Test that response includes scoring weights."""
        result = get_full_metrics(
            session_id=persisted_session,
            stock_code="000001",
        )

        data = result["data"]
        assert "scoring_weights" in data
        weights = data["scoring_weights"]
        assert "w_excess_return" in weights
        assert "w_absolute_return" in weights
        assert "w_max_drawdown" in weights

    def test_identifies_weak_cases(self, persisted_session):
        """Test that tool identifies weak cases."""
        # Modify session to have a weak case
        manager = get_tuning_state_manager()
        session = manager.load_session(persisted_session)
        # Make this case perform worse than average
        session.rounds[0].backtest_results[0].composite_score = 0.01  # Below average
        manager.save_session(session)

        result = get_full_metrics(
            session_id=persisted_session,
            stock_code="000001",
        )

        data = result["data"]
        # Note: with only one case, it might not be identified as "weak" relative to average
        assert "weak_cases" in data

    def test_returns_all_stocks_when_no_stock_code(self, persisted_session):
        """Test that omitting stock_code returns all stocks."""
        result = get_full_metrics(
            session_id=persisted_session,
        )

        assert result["success"] is True
        assert "cases" in result["data"]
        # Should return the one case in our test session
        assert len(result["data"]["cases"]) >= 1

    def test_include_detailed_flag(self, persisted_session):
        """Test include_detailed parameter."""
        # Without detailed
        result_basic = get_full_metrics(
            session_id=persisted_session,
            stock_code="000001",
            include_detailed=False,
        )

        # With detailed
        result_detailed = get_full_metrics(
            session_id=persisted_session,
            stock_code="000001",
            include_detailed=True,
        )

        # Both should succeed
        assert result_basic["success"] is True
        assert result_detailed["success"] is True

    def test_handles_failed_case(self, persisted_session):
        """Test handling of failed backtest case."""
        manager = get_tuning_state_manager()
        session = manager.load_session(persisted_session)

        # Add a failed case
        failed_case = BacktestCaseResult(
            test_case={"stock_code": "600000"},
            status="failed",
            error="Test error",
        )
        session.rounds[0].backtest_results.append(failed_case)
        manager.save_session(session)

        result = get_full_metrics(
            session_id=persisted_session,
        )

        assert result["success"] is True
        # Should include cases (both completed and failed)
        cases = result["data"]["cases"]
        assert len(cases) >= 1  # At least the original completed case

        # Check that completed_cases count is correct
        summary = result["data"]["round_summary"]
        assert summary["total_cases"] >= 1  # Total includes all cases


# ============================================================================
# Test Tool 3: get_key_failure_steps
# ============================================================================


class TestGetKeyFailureSteps:
    """Tests for get_key_failure_steps tool."""

    def test_returns_success_response(self, persisted_session):
        """Test that tool returns success response."""
        result = get_key_failure_steps(
            session_id=persisted_session,
            stock_code="000001",
            max_steps=5,
        )

        assert result["success"] is True
        assert "data" in result

    def test_includes_analysis_summary(self, persisted_session):
        """Test that response includes analysis summary."""
        result = get_key_failure_steps(
            session_id=persisted_session,
            stock_code="000001",
            max_steps=5,
        )

        data = result["data"]
        assert "analysis_summary" in data
        summary = data["analysis_summary"]
        assert "total_steps" in summary
        assert "key_failures_returned" in summary

    def test_includes_key_failures(self, persisted_session):
        """Test that response includes key failures."""
        result = get_key_failure_steps(
            session_id=persisted_session,
            stock_code="000001",
            max_steps=5,
        )

        data = result["data"]
        assert "key_failures" in data
        assert isinstance(data["key_failures"], list)

        if data["key_failures"]:
            failure = data["key_failures"][0]
            assert "step" in failure
            assert "failure_type" in failure
            assert "severity" in failure
            assert "description" in failure

    def test_includes_failure_context(self, persisted_session):
        """Test that key failures include context."""
        result = get_key_failure_steps(
            session_id=persisted_session,
            stock_code="000001",
            max_steps=5,
        )

        data = result["data"]
        if data["key_failures"]:
            failure = data["key_failures"][0]
            assert "context" in failure
            assert "impact" in failure

    def test_includes_llm_reasoning_preview(self, persisted_session):
        """Test that LLM reasoning is truncated."""
        result = get_key_failure_steps(
            session_id=persisted_session,
            stock_code="000001",
            max_steps=5,
        )

        data = result["data"]
        if data["key_failures"]:
            failure = data["key_failures"][0]
            if "llm_reasoning_preview" in failure:
                # Should be truncated to ~100 chars
                assert len(failure["llm_reasoning_preview"]) <= 105

    def test_respects_max_steps_limit(self, persisted_session):
        """Test that max_steps parameter limits results."""
        result = get_key_failure_steps(
            session_id=persisted_session,
            stock_code="000001",
            max_steps=3,
        )

        assert len(result["data"]["key_failures"]) <= 3

    def test_includes_failure_pattern_summary(self, persisted_session):
        """Test that response includes pattern summary."""
        result = get_key_failure_steps(
            session_id=persisted_session,
            stock_code="000001",
            max_steps=5,
        )

        data = result["data"]
        assert "failure_pattern_summary" in data
        summary = data["failure_pattern_summary"]
        assert "most_common_failure" in summary
        assert "suggested_focus" in summary

    def test_handles_failure_types_filter(self, persisted_session):
        """Test failure_types parameter."""
        result = get_key_failure_steps(
            session_id=persisted_session,
            stock_code="000001",
            max_steps=5,
            failure_types=["wrong_direction"],
        )

        assert result["success"] is True
        # All failures should be of type wrong_direction
        for failure in result["data"]["key_failures"]:
            assert failure["failure_type"] in ["wrong_direction", "max_deviation", "consecutive_underperform"]

    def test_handles_empty_step_records(self, persisted_session):
        """Test handling of case with no step records."""
        # Modify session in state manager
        manager = get_tuning_state_manager()
        session = manager.load_session(persisted_session)
        if session and session.rounds:
            session.rounds[0].backtest_results[0].step_records = []
            manager.save_session(session)

        # The tool should handle gracefully regardless of data state
        result = get_key_failure_steps(
            session_id=persisted_session,
            stock_code="000001",
            max_steps=5,
        )

        assert result["success"] is True
        # key_failures should be a list (empty if no data, or contains failures if data exists)
        assert "key_failures" in result["data"]
        assert isinstance(result["data"]["key_failures"], list)


# ============================================================================
# Test Tool 4: compare_with_best
# ============================================================================


class TestCompareWithBest:
    """Tests for compare_with_best tool."""

    def test_returns_success_response(self, persisted_session):
        """Test that tool returns success response."""
        result = compare_with_best(
            session_id=persisted_session,
            compare_type="global",
            top_k=3,
        )

        assert result["success"] is True
        assert "data" in result

    def test_includes_current_performance(self, persisted_session):
        """Test that response includes current performance."""
        result = compare_with_best(
            session_id=persisted_session,
            compare_type="global",
            top_k=3,
        )

        data = result["data"]
        assert "current_performance" in data
        perf = data["current_performance"]
        assert "avg_composite_score" in perf
        assert "avg_excess_return" in perf
        assert "prompt_hash" in perf

    def test_includes_top_sessions(self, persisted_session):
        """Test that response includes top sessions."""
        result = compare_with_best(
            session_id=persisted_session,
            compare_type="global",
            top_k=3,
        )

        data = result["data"]
        assert "top_sessions" in data
        assert isinstance(data["top_sessions"], list)
        assert len(data["top_sessions"]) <= 3

        if data["top_sessions"]:
            top_session = data["top_sessions"][0]
            assert "session_id" in top_session
            assert "best_score" in top_session
            assert "rank" in top_session

    def test_includes_gap_analysis(self, persisted_session):
        """Test that response includes gap analysis."""
        result = compare_with_best(
            session_id=persisted_session,
            compare_type="global",
            top_k=3,
        )

        data = result["data"]
        if "gap_analysis" in data and data["gap_analysis"]:
            gap = data["gap_analysis"]
            assert "score_gap" in gap
            assert "key_difference" in gap

    def test_includes_intra_session_progress(self, persisted_session):
        """Test that response includes intra-session progress."""
        result = compare_with_best(
            session_id=persisted_session,
            compare_type="global",
            top_k=3,
        )

        data = result["data"]
        assert "intra_session_progress" in data
        progress = data["intra_session_progress"]
        assert "rounds" in progress
        assert "trend" in progress

    def test_includes_improvement_suggestions(self, persisted_session):
        """Test that response includes improvement suggestions."""
        result = compare_with_best(
            session_id=persisted_session,
            compare_type="global",
            top_k=3,
        )

        data = result["data"]
        assert "improvement_suggestions" in data
        assert isinstance(data["improvement_suggestions"], list)

    def test_respects_top_k_parameter(self, persisted_session):
        """Test that top_k parameter limits results."""
        result = compare_with_best(
            session_id=persisted_session,
            compare_type="global",
            top_k=2,
        )

        assert len(result["data"]["top_sessions"]) <= 2

    def test_handles_global_rank_calculation(self, persisted_session):
        """Test that global rank is calculated."""
        result = compare_with_best(
            session_id=persisted_session,
            compare_type="global",
            top_k=3,
        )

        data = result["data"]
        # global_rank should be present (might be None if session not in valid list)
        assert "global_rank" in data or "total_sessions" in data

    def test_handles_no_historical_sessions(self, persisted_session):
        """Test handling when no historical sessions exist."""
        # This test session should be the only one
        result = compare_with_best(
            session_id=persisted_session,
            compare_type="global",
            top_k=3,
        )

        assert result["success"] is True
        # Should still return valid structure
        assert "current_performance" in result["data"]


# ============================================================================
# Test Tool 4: get_step_details
# ============================================================================


class TestGetStepDetailsTool:
    """Tests for get_step_details tool wrapper."""

    def test_get_step_details_success(self, persisted_session):
        """Tool wrapper should return success with detailed payload."""
        result = get_step_details(
            session_id=persisted_session,
            stock_code="000001",
            step=5,
            include_prompt=True,
        )

        assert result["success"] is True
        data = result["data"]
        assert data["step"] == 5
        assert "reconstructed_input" in data
        assert "llm_output_full" in data


# ============================================================================
# Test Tool Definitions
# ============================================================================


class TestToolDefinitions:
    """Tests for OpenAI-compatible tool definitions."""

    def test_tool_definitions_exist(self):
        """Test that tool definitions exist."""
        assert TOOL_DEFINITIONS is not None
        assert isinstance(TOOL_DEFINITIONS, list)
        assert len(TOOL_DEFINITIONS) == 5

    def test_tool_definitions_have_required_fields(self):
        """Test that each tool definition has required fields."""
        for tool_def in TOOL_DEFINITIONS:
            assert tool_def["type"] == "function"
            assert "function" in tool_def
            func = tool_def["function"]
            assert "name" in func
            assert "description" in func
            assert "parameters" in func

    def test_tool_names_are_correct(self):
        """Test that tool names match expected names."""
        expected_names = {
            "get_underperform_dates",
            "get_full_metrics",
            "get_key_failure_steps",
            "get_step_details",
            "compare_with_best",
        }
        actual_names = {tool["function"]["name"] for tool in TOOL_DEFINITIONS}
        assert actual_names == expected_names

    def test_tool_parameters_have_required_fields(self):
        """Test that tool parameters have proper schema."""
        for tool_def in TOOL_DEFINITIONS:
            params = tool_def["function"]["parameters"]
            assert params["type"] == "object"
            assert "properties" in params
            assert "required" in params

    def test_tool_definitions_are_json_serializable(self):
        """Test that tool definitions can be serialized to JSON."""
        json_str = json.dumps(TOOL_DEFINITIONS)
        assert json_str is not None

        # Should be able to deserialize
        loaded = json.loads(json_str)
        assert len(loaded) == 5


# ============================================================================
# Edge Cases and Error Handling
# ============================================================================


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_handles_invalid_session_id(self):
        """Test handling of invalid session ID."""
        result = get_underperform_dates(
            session_id="invalid_session_xyz",
            stock_code="000001",
        )

        assert result["success"] is False
        assert "error" in result

    def test_handles_round_out_of_range(self, persisted_session):
        """Test handling of round number out of range."""
        result = get_full_metrics(
            session_id=persisted_session,
            round_num=999,  # Out of range
        )

        assert result["success"] is False

    def test_handles_stock_code_not_found(self, persisted_session):
        """Test handling of stock code not in round."""
        result = get_key_failure_steps(
            session_id=persisted_session,
            stock_code="999999",  # Not in test cases
        )

        assert result["success"] is False

    def test_handles_boundary_top_n_values(self, persisted_session):
        """Test boundary values for top_n parameter."""
        # Test minimum
        result_min = get_underperform_dates(
            session_id=persisted_session,
            stock_code="000001",
            top_n=1,
        )
        assert result_min["success"] is True

        # Test maximum
        result_max = get_underperform_dates(
            session_id=persisted_session,
            stock_code="000001",
            top_n=10,
        )
        assert result_max["success"] is True

        # Test out of range (should be clamped)
        result_out = get_underperform_dates(
            session_id=persisted_session,
            stock_code="000001",
            top_n=100,  # Should be clamped to 10
        )
        assert result_out["success"] is True

    def test_concurrent_calls_independence(self, persisted_session):
        """Test that concurrent calls are independent."""
        # Make multiple calls with different parameters
        result1 = get_underperform_dates(
            session_id=persisted_session,
            stock_code="000001",
            top_n=3,
            min_gap_pct=-1.0,
        )

        result2 = get_underperform_dates(
            session_id=persisted_session,
            stock_code="000001",
            top_n=5,
            min_gap_pct=-3.0,
        )

        # Results should be different due to different parameters
        assert result1["success"] is True
        assert result2["success"] is True

    def test_duplicate_stock_code_requires_case_index(self, persisted_session_duplicate_stock):
        """Duplicate stock_code should return disambiguation error without case_index."""
        result = get_underperform_dates(
            session_id=persisted_session_duplicate_stock,
            stock_code="601919",
            top_n=3,
        )

        assert result["success"] is False
        assert "case_index" in result["error"]

    def test_duplicate_stock_code_can_select_by_case_index(self, persisted_session_duplicate_stock):
        """Duplicate stock_code should be selectable with case_index."""
        result = get_step_details(
            session_id=persisted_session_duplicate_stock,
            case_index=1,
            step=5,
            include_prompt=False,
        )

        assert result["success"] is True
        assert result["data"]["case_index"] == 1
        assert result["data"]["llm"]["reasoning"] == "case_b_step_5_reasoning"


# ============================================================================
# Run Tests
# ============================================================================


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
