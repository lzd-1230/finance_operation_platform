"""
End-to-End Integration Tests for Judge Function Call Flow.

Validates the complete Function Call workflow:
1. FailureAnalyzer correctly identifies key failure points
2. Tool functions return structured data
3. JudgeLLMClient correctly handles tool calling
4. Judge can proactively fetch information during tuning

Test Scenarios:
1. Single tool call test
2. Multiple tool calls test
3. Hybrid mode test (pre-injected + tool call)
4. Error handling test
"""

import pytest
import os
import sys
import json
from datetime import datetime
from unittest.mock import Mock, MagicMock, patch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from backend.prompt_tuning.judge import JudgeLLMClient
from backend.prompt_tuning.judge_tools import (
    get_underperform_dates,
    get_full_metrics,
    get_key_failure_steps,
    compare_with_best,
    TOOL_DEFINITIONS,
)
from backend.prompt_tuning.failure_analyzer import FailureAnalyzer, FailurePoint
from backend.prompt_tuning.models import (
    JudgeLLMConfig,
    TuningRound,
    TuningSession,
    BacktestCaseResult,
    ScoringWeights,
)
from backend.prompt_tuning.session_manager import get_tuning_session_manager
from backend.prompt_tuning.state_manager import get_tuning_state_manager


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def sample_step_records_with_failures():
    """Create step records with clear failure patterns for testing."""
    records = []
    base_date = datetime(2024, 1, 1)

    for i in range(30):
        # Create varied patterns:
        # Steps 0-9: Normal performance
        # Steps 10-14: Consecutive underperformance (5 days)
        # Steps 15-19: Mixed
        # Step 20: Maximum deviation point
        # Steps 21-29: Recovery

        if i in [10, 11, 12, 13, 14]:  # Consecutive underperform
            gap_pct = -3.0 - (i - 10) * 0.5  # -3.0, -3.5, -4.0, -4.5, -5.0
            action = 0.3  # Buying while market drops
        elif i == 20:  # Max deviation
            gap_pct = -8.0
            action = 0.5
        elif i in [5, 15, 25]:  # Wrong direction (buy before drop)
            gap_pct = -1.5
            action = 0.6  # Strong buy, but next day drops
        else:
            gap_pct = 0.5 if i % 2 == 0 else -0.3
            action = 0.2 if i % 2 == 0 else -0.1

        # Simulate price movements for wrong_decision detection
        next_price_change = 0.0
        if i in [5, 15, 25]:  # These are wrong decision points
            next_price_change = -0.03  # -3% drop next day
        elif i in [10, 11, 12, 13, 14]:  # Underperform periods
            next_price_change = -0.02
        else:
            next_price_change = 0.01 if i % 2 == 0 else -0.005

        records.append({
            "step": i,
            "date": (base_date.replace(day=1) + __import__("datetime").timedelta(days=i)).strftime("%Y-%m-%d"),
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
                "raw_action": action,
                "type": "buy" if action > 0 else "sell" if action < 0 else "hold",
            },
            "market_data": {
                "open": 10.0 + i * 0.1,
                "close": 10.0 + i * 0.1 + next_price_change * 100,
                "high": 10.0 + i * 0.1 + 0.1,
                "low": 10.0 + i * 0.1 - 0.05,
                "volume": 1000000,
            },
            "output": {
                "reasoning": f"Step {i} reasoning: Market analysis and trading decision"
            },
        })

    return records


@pytest.fixture
def multi_case_round(sample_step_records_with_failures):
    """Create a tuning round with multiple test cases."""
    case1 = BacktestCaseResult(
        test_case={
            "stock_code": "000001",
            "start_date": "2024-01-01",
            "end_date": "2024-01-31",
            "label": "震荡市测试",
        },
        status="completed",
        metrics={
            "sharpe_ratio": 1.2,
            "win_rate": 0.55,
            "total_trades": 25,
        },
        total_return=8.5,
        buy_and_hold_return=5.2,
        excess_return=3.3,
        max_drawdown=-12.5,
        composite_score=0.0825,
        step_records=sample_step_records_with_failures,
        detailed_metrics={
            "daily_returns": [0.005] * 30,
        },
    )

    case2 = BacktestCaseResult(
        test_case={
            "stock_code": "600000",
            "start_date": "2024-01-01",
            "end_date": "2024-01-31",
            "label": "熊市测试",
        },
        status="completed",
        metrics={
            "sharpe_ratio": 0.8,
            "win_rate": 0.45,
            "total_trades": 22,
        },
        total_return=-5.2,
        buy_and_hold_return=-8.1,
        excess_return=2.9,
        max_drawdown=-18.5,
        composite_score=0.0520,
        step_records=sample_step_records_with_failures[:20],  # Less data
    )

    return TuningRound(
        round_number=0,
        system_prompt="Initial prompt for testing",
        backtest_results=[case1, case2],
        avg_composite_score=0.0673,
        avg_excess_return=3.1,
        avg_absolute_return=1.65,
        avg_max_drawdown=-15.5,
        status="completed",
    )


@pytest.fixture
def persisted_multi_session(multi_case_round):
    """Create and persist a multi-case session."""
    session = TuningSession(
        session_id="e2e_test_session_001",
        status="running",
        config={
            "max_rounds": 5,
            "test_cases": [
                {"stock_code": "000001", "label": "震荡市"},
                {"stock_code": "600000", "label": "熊市"},
            ],
            "scoring_weights": {
                "w_excess_return": 0.4,
                "w_absolute_return": 0.3,
                "w_max_drawdown": 0.3,
            },
        },
        rounds=[multi_case_round],
        current_round=0,
        best_round=0,
        best_score=0.0673,
        best_prompt="Best prompt from round 0",
        initial_prompt="Initial prompt for testing",
        created_at="2024-01-01T00:00:00",
        updated_at="2024-01-01T01:00:00",
    )

    manager = get_tuning_state_manager()
    manager.save_session(session)
    yield session.session_id

    # Cleanup
    try:
        manager.delete_session(session.session_id)
    except:
        pass


@pytest.fixture
def judge_config():
    """Create Judge LLM config."""
    return JudgeLLMConfig(
        api_base_url="https://api.test.com/v1",
        api_key="test-key-e2e",
        model="test-model-e2e",
        temperature=0.1,
        max_tokens=4096,
    )


@pytest.fixture
def sample_weights():
    """Create scoring weights."""
    return ScoringWeights(
        w_excess_return=0.4,
        w_absolute_return=0.3,
        w_max_drawdown=0.3,
    )


# ============================================================================
# Scenario 1: Single Tool Call E2E Test
# ============================================================================


class TestSingleToolCallE2E:
    """Test complete flow with single tool call."""

    def test_get_key_failure_steps_flow(self, persisted_multi_session):
        """
        E2E: FailureAnalyzer -> get_key_failure_steps -> JudgeLLMClient

        Validates:
        1. FailureAnalyzer identifies correct failure patterns
        2. Tool returns structured data
        3. Data is ready for LLM consumption
        """
        # Step 1: Call tool directly
        result = get_key_failure_steps(
            session_id=persisted_multi_session,
            stock_code="000001",
            max_steps=5,
        )

        # Step 2: Verify tool response structure
        assert result["success"] is True
        assert "data" in result

        data = result["data"]
        assert "key_failures" in data
        assert "failure_pattern_summary" in data
        assert "analysis_summary" in data

        # Step 3: Verify failure analysis is meaningful
        failures = data["key_failures"]
        assert isinstance(failures, list)
        assert len(failures) <= 5

        if failures:
            failure = failures[0]
            # Each failure should have actionable info
            assert "step" in failure
            assert "failure_type" in failure
            assert "severity" in failure
            assert "description" in failure
            assert "context" in failure
            assert "impact" in failure

            # Verify severity is normalized
            assert 0.0 <= failure["severity"] <= 1.0

        # Step 4: Verify pattern summary provides high-level insights
        pattern_summary = data["failure_pattern_summary"]
        assert "most_common_failure" in pattern_summary
        assert "suggested_focus" in pattern_summary

    def test_get_underperform_dates_flow(self, persisted_multi_session):
        """
        E2E: get_underperform_dates with context-aware sampling.

        Validates:
        1. Correct identification of underperform dates
        2. Context-aware sampling returns key dates
        3. Summary statistics are accurate
        """
        result = get_underperform_dates(
            session_id=persisted_multi_session,
            stock_code="000001",
            top_n=5,
            min_gap_pct=-1.0,
        )

        assert result["success"] is True
        data = result["data"]

        # Verify key dates are context-aware
        key_dates = data["key_dates"]
        if key_dates:
            # Each key date should have a reason
            for date_record in key_dates:
                assert "reason" in date_record
                # Reason can be dynamic (e.g., "连续跑输起点（6天）")
                # Just verify it contains key keywords
                reason = date_record["reason"]
                assert any(keyword in reason for keyword in [
                    "最大单日偏离",
                    "首次跑输",
                    "连续跑输",
                    "显著偏离",
                ]), f"Unexpected reason: {reason}"

        # Verify summary statistics
        summary = data["summary"]
        assert "worst_gap_pct" in summary
        assert "worst_gap_date" in summary
        assert "first_underperform_step" in summary

    def test_judge_llm_single_tool_call(self, judge_config, multi_case_round, sample_weights, persisted_multi_session):
        """
        E2E: JudgeLLMClient with single tool call scenario.

        Validates:
        1. LLM correctly invokes tool
        2. Tool result is processed
        3. Final prompt is generated
        """
        client = JudgeLLMClient(judge_config)

        # Mock LLM responses
        # First: LLM calls get_key_failure_steps
        tool_call_response = Mock()
        tool_call_response.choices = [
            Mock(
                finish_reason="tool_calls",
                message=Mock(
                    content=None,
                    tool_calls=[
                        Mock(
                            id="call_e2e_001",
                            function=Mock(
                                name="get_key_failure_steps",
                                arguments=json.dumps({
                                    "session_id": persisted_multi_session,
                                    "stock_code": "000001",
                                    "max_steps": 3,
                                }),
                            ),
                        )
                    ],
                ),
            )
        ]

        # Second: LLM generates final response
        final_response = Mock()
        final_response.choices = [
            Mock(
                finish_reason="stop",
                message=Mock(
                    content=json.dumps({
                        "analysis": "Based on failure analysis, identified consecutive underperformance in steps 10-14 and maximum deviation at step 20.",
                        "new_prompt": "Optimized prompt with improved risk control for consecutive down days and better position sizing during high volatility.",
                    }),
                    tool_calls=None,
                ),
            )
        ]

        with patch.object(client, "_get_client") as mock_get_client:
            mock_client = Mock()
            mock_client.chat.completions.create.side_effect = [
                tool_call_response,
                final_response,
            ]
            mock_get_client.return_value = mock_client

            result = client.call_with_tools(
                current_prompt="Initial prompt",
                current_round=multi_case_round,
                history_rounds=[],
                weights=sample_weights,
                session_id=persisted_multi_session,
            )

        # Verify result
        assert result["new_prompt"] != ""
        assert "Optimized prompt" in result["new_prompt"]
        assert "analysis" in result

        # Verify two API calls (tool call + final)
        assert mock_client.chat.completions.create.call_count == 2


# ============================================================================
# Scenario 2: Multiple Tool Calls E2E Test
# ============================================================================


class TestMultipleToolCallsE2E:
    """Test complete flow with multiple tool calls in one turn."""

    def test_judge_llm_multiple_tool_calls(self, judge_config, multi_case_round, sample_weights, persisted_multi_session):
        """
        E2E: JudgeLLMClient calls multiple tools in sequence.

        Validates:
        1. LLM calls multiple tools (get_full_metrics + get_key_failure_steps)
        2. All tool results are processed correctly
        3. Final prompt synthesis uses all information
        """
        client = JudgeLLMClient(judge_config)

        # First: LLM calls two tools in parallel
        multi_tool_response = Mock()
        multi_tool_response.choices = [
            Mock(
                finish_reason="tool_calls",
                message=Mock(
                    content=None,
                    tool_calls=[
                        Mock(
                            id="call_multi_001",
                            function=Mock(
                                name="get_full_metrics",
                                arguments=json.dumps({"session_id": persisted_multi_session}),
                            ),
                        ),
                        Mock(
                            id="call_multi_002",
                            function=Mock(
                                name="get_key_failure_steps",
                                arguments=json.dumps({
                                    "session_id": persisted_multi_session,
                                    "stock_code": "000001",
                                    "max_steps": 3,
                                }),
                            ),
                        ),
                    ],
                ),
            )
        ]

        # Second: LLM synthesizes and generates prompt
        final_response = Mock()
        final_response.choices = [
            Mock(
                finish_reason="stop",
                message=Mock(
                    content=json.dumps({
                        "analysis": "Analyzed both overall metrics and key failure steps. Found that震荡市 case has consecutive underperformance issues.",
                        "new_prompt": "Enhanced prompt with metrics-aware trading rules and failure pattern mitigation.",
                    }),
                    tool_calls=None,
                ),
            )
        ]

        with patch.object(client, "_get_client") as mock_get_client:
            mock_client = Mock()
            mock_client.chat.completions.create.side_effect = [
                multi_tool_response,
                final_response,
            ]
            mock_get_client.return_value = mock_client

            result = client.call_with_tools(
                current_prompt="Initial prompt",
                current_round=multi_case_round,
                history_rounds=[],
                weights=sample_weights,
                session_id=persisted_multi_session,
            )

        # Verify result
        assert result["new_prompt"] != ""
        assert "Enhanced prompt" in result["new_prompt"]

        # Verify tool calls were made
        assert mock_client.chat.completions.create.call_count == 2

    def test_tool_call_chain_with_compare(self, judge_config, multi_case_round, sample_weights, persisted_multi_session):
        """
        E2E: Chain of tool calls including compare_with_best.

        Validates:
        1. LLM calls compare_with_best
        2. Then calls get_key_failure_steps
        3. Generates optimized prompt based on comparison
        """
        client = JudgeLLMClient(judge_config)

        # First: compare_with_best
        compare_response = Mock()
        compare_response.choices = [
            Mock(
                finish_reason="tool_calls",
                message=Mock(
                    content=None,
                    tool_calls=[
                        Mock(
                            id="call_compare_001",
                            function=Mock(
                                name="compare_with_best",
                                arguments=json.dumps({
                                    "session_id": persisted_multi_session,
                                    "compare_type": "global",
                                }),
                            ),
                        )
                    ],
                ),
            )
        ]

        # Second: get_key_failure_steps
        failure_response = Mock()
        failure_response.choices = [
            Mock(
                finish_reason="tool_calls",
                message=Mock(
                    content=None,
                    tool_calls=[
                        Mock(
                            id="call_failure_001",
                            function=Mock(
                                name="get_key_failure_steps",
                                arguments=json.dumps({
                                    "session_id": persisted_multi_session,
                                    "stock_code": "000001",
                                }),
                            ),
                        )
                    ],
                ),
            )
        ]

        # Third: final response
        final_response = Mock()
        final_response.choices = [
            Mock(
                finish_reason="stop",
                message=Mock(
                    content=json.dumps({
                        "analysis": "Compared with global best sessions and identified key failure patterns. Gap analysis shows 15% improvement needed.",
                        "new_prompt": "Prompt optimized based on best practices and failure pattern analysis.",
                    }),
                    tool_calls=None,
                ),
            )
        ]

        with patch.object(client, "_get_client") as mock_get_client:
            mock_client = Mock()
            mock_client.chat.completions.create.side_effect = [
                compare_response,
                failure_response,
                final_response,
            ]
            mock_get_client.return_value = mock_client

            result = client.call_with_tools(
                current_prompt="Initial prompt",
                current_round=multi_case_round,
                history_rounds=[],
                weights=sample_weights,
                session_id=persisted_multi_session,
                max_tool_iterations=5,
            )

        # Verify result
        assert result["new_prompt"] != ""
        assert "optimized" in result["new_prompt"].lower()

        # Verify three iterations
        assert mock_client.chat.completions.create.call_count == 3


# ============================================================================
# Scenario 3: Hybrid Mode Test (Pre-injected + Tool Call)
# ============================================================================


class TestHybridModeE2E:
    """Test hybrid mode with pre-injected context and on-demand tool calls."""

    def test_preinjected_context_with_tool_call(
        self, judge_config, multi_case_round, sample_weights, persisted_multi_session
    ):
        """
        E2E: Pre-injected MCP context + on-demand tool call.

        Validates:
        1. Initial prompt contains pre-injected context
        2. LLM can still call tools for more info
        3. Final prompt uses both sources
        """
        client = JudgeLLMClient(judge_config)

        captured_messages = []

        # Mock build_judge_context_summary to inject context
        with patch(
            "backend.prompt_tuning.judge.build_judge_context_summary"
        ) as mock_build_context:
            mock_build_context.return_value = "## Pre-injected Analysis\n- Avg score: 0.0673\n- Trend: improving"

            # First: LLM requests tool call despite having context
            tool_response = Mock()
            tool_response.choices = [
                Mock(
                    finish_reason="tool_calls",
                    message=Mock(
                        content=None,
                        tool_calls=[
                            Mock(
                                id="call_hybrid_001",
                                function=Mock(
                                    name="get_underperform_dates",
                                    arguments=json.dumps({
                                        "session_id": persisted_multi_session,
                                        "stock_code": "000001",
                                    }),
                                ),
                            )
                        ],
                    ),
                )
            ]

            # Second: final response
            final_response = Mock()
            final_response.choices = [
                Mock(
                    finish_reason="stop",
                    message=Mock(
                        content=json.dumps({
                            "analysis": "Used pre-injected context and underperform dates analysis for comprehensive optimization.",
                            "new_prompt": "Hybrid optimized prompt combining MCP insights and tool data.",
                        }),
                        tool_calls=None,
                    ),
                )
            ]

            def capture_create(**kwargs):
                captured_messages.extend(kwargs.get("messages", []))
                # Return responses in order
                if len(captured_messages) <= 3:  # Initial + tool result
                    return tool_response
                else:
                    return final_response

            with patch.object(client, "_get_client") as mock_get_client:
                mock_client = Mock()
                mock_client.chat.completions.create = capture_create
                mock_get_client.return_value = mock_client

                result = client.call_with_tools(
                    current_prompt="Initial prompt",
                    current_round=multi_case_round,
                    history_rounds=[],
                    weights=sample_weights,
                    session_id=persisted_multi_session,
                )

        # Verify pre-injected context was included
        assert len(captured_messages) >= 2
        user_message = captured_messages[1]["content"]
        assert "Pre-injected Analysis" in user_message

        # Verify result
        assert result["new_prompt"] != ""
        assert "Hybrid" in result["new_prompt"]

    def test_context_aware_token_efficiency(
        self, judge_config, multi_case_round, sample_weights, persisted_multi_session
    ):
        """
        E2E: Verify token efficiency with context-aware sampling.

        Validates:
        1. Tool responses are concise (not returning full data)
        2. Key information is prioritized
        3. Token usage is reasonable
        """
        # Get tool responses
        failures_result = get_key_failure_steps(
            session_id=persisted_multi_session,
            stock_code="000001",
            max_steps=5,
        )

        dates_result = get_underperform_dates(
            session_id=persisted_multi_session,
            stock_code="000001",
            top_n=5,
        )

        # Verify responses are reasonably sized
        failures_json = json.dumps(failures_result, ensure_ascii=False)
        dates_json = json.dumps(dates_result, ensure_ascii=False)

        # Each tool response should be < 5KB for typical data
        assert len(failures_json) < 5000, f"Failures response too large: {len(failures_json)}"
        assert len(dates_json) < 5000, f"Dates response too large: {len(dates_json)}"

        # Verify key information is present
        if failures_result["data"]["key_failures"]:
            # Should have actionable info
            assert "description" in failures_result["data"]["key_failures"][0]
            assert "suggested_focus" in failures_result["data"]["failure_pattern_summary"]


# ============================================================================
# Scenario 4: Error Handling E2E Test
# ============================================================================


class TestErrorHandlingE2E:
    """Test error handling across the complete flow."""

    def test_tool_execution_error_recovery(
        self, judge_config, multi_case_round, sample_weights
    ):
        """
        E2E: Tool execution error + recovery.

        Validates:
        1. Tool error is caught
        2. Error message is returned to LLM
        3. LLM can still generate response
        """
        client = JudgeLLMClient(judge_config)

        # First: LLM calls tool with invalid params
        tool_response = Mock()
        tool_response.choices = [
            Mock(
                finish_reason="tool_calls",
                message=Mock(
                    content=None,
                    tool_calls=[
                        Mock(
                            id="call_error_001",
                            function=Mock(
                                name="get_key_failure_steps",
                                arguments=json.dumps({
                                    "session_id": "invalid_session_xyz",
                                    "stock_code": "999999",
                                }),
                            ),
                        )
                    ],
                ),
            )
        ]

        # Second: LLM recovers with fallback
        final_response = Mock()
        final_response.choices = [
            Mock(
                finish_reason="stop",
                message=Mock(
                    content=json.dumps({
                        "analysis": "Tool call failed but continuing with available data.",
                        "new_prompt": "Fallback prompt based on general analysis.",
                    }),
                    tool_calls=None,
                ),
            )
        ]

        with patch.object(client, "_get_client") as mock_get_client:
            mock_client = Mock()
            mock_client.chat.completions.create.side_effect = [
                tool_response,
                final_response,
            ]
            mock_get_client.return_value = mock_client

            result = client.call_with_tools(
                current_prompt="Initial prompt",
                current_round=multi_case_round,
                history_rounds=[],
                weights=sample_weights,
                session_id="invalid_session_xyz",
            )

        # Should still get a result
        assert result["new_prompt"] != ""
        assert "Fallback" in result["new_prompt"]

    def test_max_iterations_handling(
        self, judge_config, multi_case_round, sample_weights
    ):
        """
        E2E: Max tool iterations reached.

        Validates:
        1. Loop terminates after max iterations
        2. Proper error message is returned
        """
        client = JudgeLLMClient(judge_config)

        # Always return tool calls (infinite loop scenario)
        loop_response = Mock()
        loop_response.choices = [
            Mock(
                finish_reason="tool_calls",
                message=Mock(
                    content=None,
                    tool_calls=[
                        Mock(
                            id="call_loop_001",
                            function=Mock(
                                name="get_full_metrics",
                                arguments=json.dumps({"session_id": "test"}),
                            ),
                        )
                    ],
                ),
            )
        ]

        with patch.object(client, "_get_client") as mock_get_client:
            mock_client = Mock()
            mock_client.chat.completions.create.return_value = loop_response
            mock_get_client.return_value = mock_client

            result = client.call_with_tools(
                current_prompt="Initial prompt",
                current_round=multi_case_round,
                history_rounds=[],
                weights=sample_weights,
                max_tool_iterations=3,
            )

        # Should stop after max iterations
        assert result["new_prompt"] == ""
        assert "最大工具调用次数" in result["analysis"]

        # Verify exactly 3 iterations
        assert mock_client.chat.completions.create.call_count == 3


# ============================================================================
# Scenario 5: Token Efficiency Validation
# ============================================================================


class TestTokenEfficiencyE2E:
    """Test token efficiency across tools."""

    def test_tool_response_size_limits(
        self, persisted_multi_session, sample_step_records_with_failures
    ):
        """
        E2E: Verify tool responses are token-efficient.

        Validates:
        1. get_underperform_dates uses context-aware sampling
        2. get_key_failure_steps limits result count
        3. Responses don't include unnecessary details
        """
        # Test get_underperform_dates
        dates_result = get_underperform_dates(
            session_id=persisted_multi_session,
            stock_code="000001",
            top_n=5,
        )

        # Should return at most 5 dates
        assert len(dates_result["data"]["key_dates"]) <= 5

        # Test get_key_failure_steps
        failures_result = get_key_failure_steps(
            session_id=persisted_multi_session,
            stock_code="000001",
            max_steps=3,
        )

        # Should return at most 3 failures
        assert len(failures_result["data"]["key_failures"]) <= 3

        # Test get_full_metrics without detailed
        metrics_result = get_full_metrics(
            session_id=persisted_multi_session,
            stock_code="000001",
            include_detailed=False,
        )

        # Should not include detailed_metrics
        cases = metrics_result["data"]["cases"]
        if cases:
            # detailed_metrics should not be present
            assert "detailed_metrics" not in cases[0] or cases[0].get("detailed_metrics") is None

    def test_llm_reasoning_truncation(
        self, persisted_multi_session
    ):
        """
        E2E: Verify LLM reasoning is truncated in tool responses.

        Validates:
        1. Reasoning previews are truncated to ~100 chars
        2. Full reasoning is not included in tool responses
        """
        result = get_key_failure_steps(
            session_id=persisted_multi_session,
            stock_code="000001",
            max_steps=5,
        )

        failures = result["data"]["key_failures"]
        for failure in failures:
            if "llm_reasoning_preview" in failure:
                # Should be truncated to ~100 chars
                assert len(failure["llm_reasoning_preview"]) <= 105  # Allow small buffer


# ============================================================================
# Scenario 6: Complete Workflow Integration
# ============================================================================


class TestCompleteWorkflowE2E:
    """Test complete end-to-end workflow."""

    def test_full_tuning_round_workflow(
        self, judge_config, persisted_multi_session, sample_weights
    ):
        """
        E2E: Complete tuning round with multiple tool interactions.

        Simulates a complete tuning round:
        1. Pre-injected context from MCP
        2. LLM analyzes and calls tools
        3. Multiple rounds of tool calls
        4. Final prompt generation
        """
        client = JudgeLLMClient(judge_config)

        # Load session
        manager = get_tuning_state_manager()
        session = manager.load_session(persisted_multi_session)
        current_round = session.rounds[0]

        # Simulate realistic LLM behavior
        responses = []

        # Response 1: LLM requests metrics
        responses.append(
            Mock(
                choices=[
                    Mock(
                        finish_reason="tool_calls",
                        message=Mock(
                            content=None,
                            tool_calls=[
                                Mock(
                                    id="call_workflow_1",
                                    function=Mock(
                                        name="get_full_metrics",
                                        arguments=json.dumps({"session_id": persisted_multi_session}),
                                    ),
                                )
                            ],
                        ),
                    )
                ]
            )
        )

        # Response 2: LLM requests failure analysis
        responses.append(
            Mock(
                choices=[
                    Mock(
                        finish_reason="tool_calls",
                        message=Mock(
                            content=None,
                            tool_calls=[
                                Mock(
                                    id="call_workflow_2",
                                    function=Mock(
                                        name="get_key_failure_steps",
                                        arguments=json.dumps({
                                            "session_id": persisted_multi_session,
                                            "stock_code": "000001",
                                            "max_steps": 3,
                                        }),
                                    ),
                                )
                            ],
                        ),
                    )
                ]
            )
        )

        # Response 3: Final prompt
        responses.append(
            Mock(
                choices=[
                    Mock(
                        finish_reason="stop",
                        message=Mock(
                            content=json.dumps({
                                "analysis": "Comprehensive analysis completed using metrics and failure patterns.",
                                "new_prompt": "Final optimized prompt with risk controls and trend recognition improvements.",
                            }),
                            tool_calls=None,
                        ),
                    )
                ]
            )
        )

        with patch.object(client, "_get_client") as mock_get_client:
            mock_client = Mock()
            mock_client.chat.completions.create.side_effect = responses
            mock_get_client.return_value = mock_client

            result = client.call_with_tools(
                current_prompt=current_round.system_prompt,
                current_round=current_round,
                history_rounds=[],
                weights=sample_weights,
                session_id=persisted_multi_session,
                max_tool_iterations=5,
            )

        # Verify complete workflow succeeded
        assert result["new_prompt"] != ""
        assert "Final optimized prompt" in result["new_prompt"]
        assert result["analysis"] != ""

        # Verify all tools were called
        assert mock_client.chat.completions.create.call_count == 3


# ============================================================================
# Run Tests
# ============================================================================


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "-s"])
