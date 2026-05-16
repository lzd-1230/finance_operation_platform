"""
Debug test to analyze actual Judge LLM behavior with tools.
"""

import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from prompt_tuning.judge import JudgeLLMClient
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


def test_tool_result_format():
    """Check the format of tool results."""
    print("=" * 60)
    print("Testing tool result format")
    print("=" * 60)

    # Test get_full_metrics with the actual session
    print("\n1. get_full_metrics:")
    result = get_full_metrics(session_id="3119f95e", round_num=0)
    if result.get("success"):
        data = result.get("data", {})
        print(f"   Keys in data: {list(data.keys())}")
        print(f"   Round summary: {data.get('round_summary')}")
        # Check if there's data
        if data.get("cases"):
            case = data["cases"][0]
            print(f"   Case keys: {list(case.keys())}")
            print(f"   Case status: {case.get('status')}")
    else:
        print(f"   Error: {result.get('error')}")

    # Test get_underperform_dates
    print("\n2. get_underperform_dates:")
    result = get_underperform_dates(session_id="3119f95e", round_num=0, stock_code="601919")
    if result.get("success"):
        data = result.get("data", {})
        print(f"   Keys in data: {list(data.keys())}")
        print(f"   total_steps: {data.get('total_steps')}")
        print(f"   key_dates: {data.get('key_dates')}")
    else:
        print(f"   Error: {result.get('error')}")

    # Test get_key_failure_steps
    print("\n3. get_key_failure_steps:")
    result = get_key_failure_steps(session_id="3119f95e", round_num=0, stock_code="601919")
    if result.get("success"):
        data = result.get("data", {})
        print(f"   Keys in data: {list(data.keys())}")
        print(f"   analysis_summary: {data.get('analysis_summary')}")
    else:
        print(f"   Error: {result.get('error')}")

    # Test compare_with_best
    print("\n4. compare_with_best:")
    result = compare_with_best(session_id="3119f95e", round_num=0)
    if result.get("success"):
        data = result.get("data", {})
        print(f"   Keys in data: {list(data.keys())}")
        print(f"   current_performance: {data.get('current_performance')}")
    else:
        print(f"   Error: {result.get('error')}")


def test_tool_result_json():
    """Test if tool results can be serialized to JSON properly."""
    print("\n" + "=" * 60)
    print("Testing tool result JSON serialization")
    print("=" * 60)

    result = get_full_metrics(session_id="3119f95e", round_num=0)
    if result.get("success"):
        try:
            json_str = json.dumps(result, ensure_ascii=False, default=str)
            print(f"   JSON length: {len(json_str)} chars")
            # Check if it's valid JSON
            parsed = json.loads(json_str)
            print(f"   Parsed back successfully: {bool(parsed)}")
        except Exception as e:
            print(f"   JSON error: {e}")


if __name__ == "__main__":
    test_tool_result_format()
    test_tool_result_json()
