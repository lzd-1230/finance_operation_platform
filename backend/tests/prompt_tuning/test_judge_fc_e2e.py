"""
E2E test to reproduce judge function call issue.

This script creates a minimal tuning session to diagnose the problem.
"""

import os
import sys
import json
import time
from datetime import datetime

# Add backend directory to path
backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, backend_dir)

from prompt_tuning.models import (
    TuningSession,
    TuningRound,
    BacktestCaseResult,
    ScoringWeights,
    JudgeLLMConfig,
)
from prompt_tuning.judge import JudgeLLMClient
from prompt_tuning.session_manager import get_tuning_session_manager
from prompt_tuning.state_manager import get_tuning_state_manager


def create_minimal_session():
    """Create a minimal tuning session for testing."""
    session = TuningSession(
        session_id="test_judge_fc",
        initial_prompt="You are a trading agent. Decide buy/sell based on market data.",
        config={
            "max_rounds": 2,
            "test_cases": [
                {
                    "stock_code": "000001",
                    "start_date": "2024-01-01",
                    "end_date": "2024-01-31",
                    "label": "测试阶段",
                }
            ],
            "scoring_weights": {
                "w_excess_return": 0.4,
                "w_absolute_return": 0.3,
                "w_max_drawdown": 0.3,
            },
        },
    )

    # Create a completed round with mock results
    round_state = TuningRound(
        round_number=0,
        system_prompt=session.initial_prompt,
        status="completed",
        avg_composite_score=0.05,
        avg_excess_return=2.5,
        avg_absolute_return=5.0,
        avg_max_drawdown=-10.0,
    )

    # Add mock backtest result
    case_result = BacktestCaseResult(
        test_case=session.config["test_cases"][0],
        status="completed",
        total_return=5.0,
        buy_and_hold_return=2.5,
        excess_return=2.5,
        max_drawdown=-10.0,
        composite_score=0.05,
        metrics={
            "sharpe_ratio": 1.0,
            "win_rate": 0.5,
            "total_trades": 10,
        },
        step_records=create_mock_step_records(),
    )

    round_state.backtest_results.append(case_result)
    session.rounds.append(round_state)

    # Save session to state manager so tools can find it
    print(f"\n[DEBUG] Saving session to state manager...")
    get_tuning_state_manager().save_session(session)
    print(f"[DEBUG] Session saved: {session.session_id}")

    return session


def create_mock_step_records():
    """Create mock step records for testing."""
    records = []
    base_date = datetime(2024, 1, 1)

    for i in range(20):
        # Simulate some underperformance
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
                "reasoning": f"Test reasoning for step {i}" * 5
            },
        })

    return records


def test_judge_function_call():
    """Test judge function call with real LLM."""
    print("=" * 80)
    print("Testing Judge Function Call")
    print("=" * 80)

    # Create test session
    print("\n[1] Creating test session...")
    session = create_minimal_session()
    print(f"Session ID: {session.session_id}")
    print(f"Initial prompt length: {len(session.initial_prompt)}")

    # Load judge config from profiles
    print("\n[2] Loading judge config...")
    # Correct path: backend/config/llm_profiles/
    backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    profile_path = os.path.join(
        backend_dir,
        "config",
        "llm_profiles",
        "vllm-judge.json"
    )

    if not os.path.exists(profile_path):
        print(f"ERROR: Profile not found: {profile_path}")
        print("Please ensure vllm-judge.json exists in backend/config/llm_profiles/")
        return

    with open(profile_path, "r", encoding="utf-8") as f:
        profile_data = json.load(f)

    print(f"Profile: {profile_data.get('name', 'Unknown')}")
    print(f"API Base: {profile_data.get('api_base_url', 'N/A')}")
    print(f"Model: {profile_data.get('model', 'N/A')}")

    # Create judge config
    judge_config = JudgeLLMConfig(
        profile_id="vllm-judge",
        use_function_call=True,
        max_tool_iterations=5,
    )

    # Create judge client
    print("\n[3] Initializing Judge client...")
    client = JudgeLLMClient(judge_config, profile_data=profile_data)
    print(f"Use function call: {client.use_function_call}")
    print(f"Max tool iterations: {client.max_tool_iterations}")

    # Prepare test data
    current_round = session.rounds[0]
    history_rounds = []
    weights = ScoringWeights(**session.config["scoring_weights"])

    print("\n[4] Calling Judge with function call support...")
    print(f"Session ID: {session.session_id}")
    print(f"Round number: {current_round.round_number}")
    print("-" * 80)

    # Tool call counter
    tool_calls_made = []

    def on_tool_call(tool_info):
        """Callback to track tool calls."""
        tool_calls_made.append(tool_info)
        print(f"\n[Tool Call #{len(tool_calls_made)}]")
        print(f"  Tool: {tool_info.get('tool')}")
        print(f"  Arguments: {json.dumps(tool_info.get('arguments', {}), indent=4)}")
        if tool_info.get('error'):
            print(f"  ERROR: {tool_info.get('error')}")
        else:
            result = tool_info.get('result', {})
            print(f"  Result type: {type(result).__name__}")
            if isinstance(result, dict):
                print(f"  Result keys: {list(result.keys())}")

    # Call judge
    start_time = time.time()
    try:
        result = client.call_with_tools(
            current_prompt=current_round.system_prompt,
            current_round=current_round,
            history_rounds=history_rounds,
            weights=weights,
            session_id=session.session_id,
            round_number=current_round.round_number,
            tools=None,  # Use default
            tool_choice="auto",
            max_tool_iterations=client.max_tool_iterations,
            max_retries=3,
            on_tool_call=on_tool_call,
        )

        elapsed_time = time.time() - start_time

        print("\n" + "=" * 80)
        print("Judge Call Completed")
        print("=" * 80)
        print(f"Elapsed time: {elapsed_time:.2f} seconds")
        print(f"Tool calls made: {len(tool_calls_made)}")
        print(f"Result keys: {list(result.keys())}")

        if result.get("new_prompt"):
            print("\n[SUCCESS] Got new prompt")
            print(f"Analysis length: {len(result.get('analysis', ''))}")
            print(f"New prompt length: {len(result['new_prompt'])}")
            print(f"\nAnalysis preview:")
            print(result.get('analysis', '')[:200] + "...")
        else:
            print("\n[FAILED] No new prompt returned")
            print(f"Analysis: {result.get('analysis', 'N/A')}")

        # Print tool call summary
        if tool_calls_made:
            print(f"\nTool Call Summary:")
            for i, tc in enumerate(tool_calls_made, 1):
                status = "OK" if not tc.get('error') else "ERROR"
                print(f"  {i}. {tc.get('tool')} [{status}]")

    except Exception as e:
        print("\n" + "=" * 80)
        print("EXCEPTION OCCURRED")
        print("=" * 80)
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_judge_function_call()
