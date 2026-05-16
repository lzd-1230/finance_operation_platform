"""
Test script to reproduce the Judge LLM function call issue.

This test simulates the exact scenario where:
1. LLM calls tools to get backtest analysis
2. Tools return data successfully
3. But LLM doesn't output valid JSON at the end
"""

import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from prompt_tuning.judge import JudgeLLMClient, _build_judge_user_prompt
from prompt_tuning.models import (
    JudgeLLMConfig,
    TuningRound,
    TuningSession,
    BacktestCaseResult,
    ScoringWeights,
)
from prompt_tuning.judge_tools import (
    get_underperform_dates,
    get_full_metrics,
    get_key_failure_steps,
    compare_with_best,
)


def create_test_session():
    """Create a test session similar to 3119f95e."""
    # Create test case result similar to what's in 3119f95e
    test_case = {
        "stock_code": "601919",
        "start_date": "2024-04-10",
        "end_date": "2024-07-15",
        "label": "601919 完整主升浪+结束"
    }

    case_result = BacktestCaseResult(
        test_case=test_case,
        status="completed",
        metrics={
            "initial_asset": 10000.0,
            "final_asset": 10499.34,
            "total_return": 4.99,
            "max_drawdown": 11.09,
            "trading_days": 65,
            "buy_count": 8,
            "sell_count": 8,
            "baseline_initial": 9990.02,
            "baseline_final": 12362.3,
            "baseline_return": 23.75,
            "excess_return": -18.75,
        },
        total_return=4.99,
        buy_and_hold_return=23.75,
        excess_return=-18.75,
        max_drawdown=11.09,
        composite_score=0.20666,
        step_records=[],  # Empty like in 3119f95e
    )

    round1 = TuningRound(
        round_number=0,
        system_prompt="test prompt",
        status="completed",
        backtest_results=[case_result],
        avg_composite_score=0.20666,
        avg_excess_return=-18.76,
        avg_absolute_return=4.99,
        avg_max_drawdown=11.09,
    )

    session = TuningSession(
        session_id="3119f95e",
        status="completed",
        config={},
        rounds=[round1],
        current_round=1,
    )

    return session, round1


def test_tool_calls_with_real_data():
    """Test if tool calls work correctly with real data."""
    session, round1 = create_test_session()

    print("=" * 60)
    print("Testing tool calls with session 3119f95e-like data")
    print("=" * 60)

    # Test get_full_metrics
    print("\n1. Testing get_full_metrics...")
    result = get_full_metrics(session_id="3119f95e", round_num=0)
    print(f"   Success: {result.get('success')}")
    if not result.get('success'):
        print(f"   Error: {result.get('error')}")
    else:
        data = result.get('data', {})
        print(f"   Round summary: avg_composite_score={data.get('round_summary', {}).get('avg_composite_score')}")
        print(f"   Cases: {len(data.get('cases', []))}")

    # Test get_underperform_dates
    print("\n2. Testing get_underperform_dates...")
    result = get_underperform_dates(
        session_id="3119f95e",
        round_num=0,
        stock_code="601919",
        top_n=5
    )
    print(f"   Success: {result.get('success')}")
    if not result.get('success'):
        print(f"   Error: {result.get('error')}")
    else:
        data = result.get('data', {})
        print(f"   Total steps: {data.get('total_steps')}")
        print(f"   Key dates: {len(data.get('key_dates', []))}")
        print(f"   Detail available: {data.get('summary', {}).get('detail_available', 'N/A')}")

    # Test get_key_failure_steps
    print("\n3. Testing get_key_failure_steps...")
    result = get_key_failure_steps(
        session_id="3119f95e",
        round_num=0,
        stock_code="601919",
        max_steps=5
    )
    print(f"   Success: {result.get('success')}")
    if not result.get('success'):
        print(f"   Error: {result.get('error')}")
    else:
        data = result.get('data', {})
        print(f"   Total steps: {data.get('analysis_summary', {}).get('total_steps')}")
        print(f"   Key failures: {len(data.get('key_failures', []))}")

    # Test compare_with_best
    print("\n4. Testing compare_with_best...")
    result = compare_with_best(
        session_id="3119f95e",
        round_num=0,
    )
    print(f"   Success: {result.get('success')}")
    if not result.get('success'):
        print(f"   Error: {result.get('error')}")
    else:
        data = result.get('data', {})
        print(f"   Current score: {data.get('current_performance', {}).get('avg_composite_score')}")


def test_judge_with_mocked_llm():
    """Test Judge LLM with mocked responses to see where it fails."""
    from unittest.mock import Mock, patch
    import json

    print("\n" + "=" * 60)
    print("Testing Judge LLM with mocked API responses")
    print("=" * 60)

    config = JudgeLLMConfig(
        api_base_url="https://api.test.com/v1",
        api_key="test-key",
        model="test-model",
        temperature=0.1,
        max_tokens=4096,
    )

    client = JudgeLLMClient(config)

    # Register real tool executors
    client._tool_executors = {
        "get_underperform_dates": get_underperform_dates,
        "get_full_metrics": get_full_metrics,
        "get_key_failure_steps": get_key_failure_steps,
        "compare_with_best": compare_with_best,
    }

    session, round1 = create_test_session()
    weights = ScoringWeights(
        w_excess_return=0.4,
        w_absolute_return=0.3,
        w_max_drawdown=0.3,
    )

    # Create a mock response that calls a tool
    tool_call_response = Mock()
    tool_call_response.choices = [
        Mock(
            finish_reason="tool_calls",
            message=Mock(
                content=None,
                tool_calls=[
                    Mock(
                        id="call_1",
                        function=Mock(
                            name="get_full_metrics",
                            arguments=json.dumps({
                                "session_id": "3119f95e",
                                "round_num": 0
                            }),
                        ),
                    )
                ],
            ),
        )
    ]

    # Create a final response with invalid JSON
    invalid_json_response = Mock()
    invalid_json_response.choices = [
        Mock(
            finish_reason="stop",
            message=Mock(
                content="This is not valid JSON at all",
                tool_calls=None,
            ),
        )
    ]

    with patch.object(client, "_get_client") as mock_get_client:
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = [
            tool_call_response,
            invalid_json_response,
        ]
        mock_get_client.return_value = mock_client

        result = client.call_with_tools(
            current_prompt="test prompt",
            current_round=round1,
            history_rounds=[],
            weights=weights,
            session_id="3119f95e",
            round_number=0,
        )

    print(f"\nResult: new_prompt='{result.get('new_prompt')[:50] if result.get('new_prompt') else '(empty)'}...'")
    print(f"Analysis: {result.get('analysis')[:100] if result.get('analysis') else '(empty)'}...")


if __name__ == "__main__":
    test_tool_calls_with_real_data()
    test_judge_with_mocked_llm()
