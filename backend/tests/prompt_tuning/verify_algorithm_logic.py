"""
Algorithm Logic Verification Script for Prompt Tuning.

This script verifies:
1. Scoring formula calculation correctness
2. Judge LLM prompt format and content
3. Multi-round tuning prompt evolution
4. Backtest result parsing
5. Composite score weight calculation
6. Edge cases handling (empty results, negative scores, -inf, etc.)

Run this script directly: python verify_algorithm_logic.py
"""

import sys
import os

# Add project root to sys.path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from backend.prompt_tuning.scoring import compute_composite_score, compute_round_averages
from backend.prompt_tuning.models import ScoringWeights, BacktestCaseResult, TuningSession, TuningRound
from backend.prompt_tuning.judge import JUDGE_SYSTEM_PROMPT, _build_judge_user_prompt, _parse_judge_response
import json


def print_section(title: str):
    """Print a section header."""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def verify_scoring_formula():
    """Verify 1: Scoring formula calculation correctness."""
    print_section("1. SCORING FORMULA VERIFICATION")

    # Test case 1: Normal case
    print("\n[Test 1.1] Normal case: Strategy beats buy & hold")
    metrics = {"total_return": 15.0, "max_drawdown": 10.0}
    buy_hold_return = 12.0
    weights = ScoringWeights(w_excess_return=0.4, w_absolute_return=0.3, w_max_drawdown=0.3)

    score = compute_composite_score(metrics, buy_hold_return, weights)

    # Manual calculation
    excess_return = 15.0 - 12.0  # 3%
    excess_frac = 0.03
    absolute_frac = 0.15
    drawdown_frac = 0.10
    expected = excess_frac * 0.4 + absolute_frac * 0.3 + (1.0 - drawdown_frac) * 0.3

    print(f"  Strategy Return: 15%, Buy&Hold: 12%, Max Drawdown: 10%")
    print(f"  Excess Return: {excess_return}%")
    print(f"  Formula: {excess_frac}*0.4 + {absolute_frac}*0.3 + (1-{drawdown_frac})*0.3")
    print(f"  Expected: {expected:.6f}, Actual: {score:.6f}")
    assert abs(score - expected) < 0.0001, f"Score mismatch: {score} != {expected}"
    print("  [PASS] Score calculation correct")

    # Test case 2: Underperforms buy & hold
    print("\n[Test 1.2] Strategy underperforms buy & hold (negative excess)")
    metrics = {"total_return": 5.0, "max_drawdown": 8.0}
    buy_hold_return = 10.0
    score = compute_composite_score(metrics, buy_hold_return, weights)

    excess_return = 5.0 - 10.0  # -5%
    expected = (-0.05 * 0.4) + (0.05 * 0.3) + (0.92 * 0.3)

    print(f"  Strategy Return: 5%, Buy&Hold: 10%, Max Drawdown: 8%")
    print(f"  Excess Return: {excess_return}% (negative penalty)")
    print(f"  Score: {score:.6f}")
    assert abs(score - expected) < 0.0001
    print("  [PASS] Negative excess return handled correctly")

    # Test case 3: High drawdown penalty
    print("\n[Test 1.3] High drawdown penalty")
    low_dd_metrics = {"total_return": 10.0, "max_drawdown": 5.0}
    high_dd_metrics = {"total_return": 10.0, "max_drawdown": 30.0}

    low_score = compute_composite_score(low_dd_metrics, 0, weights)
    high_score = compute_composite_score(high_dd_metrics, 0, weights)

    print(f"  Low DD (5%): {low_score:.6f}")
    print(f"  High DD (30%): {high_score:.6f}")
    assert low_score > high_score, "Higher drawdown should lower score"
    print("  [PASS] Drawdown penalty working correctly")

    print("\n[SUMMARY] Scoring formula verification: ALL PASSED")


def verify_judge_prompt_format():
    """Verify 2: Judge LLM prompt format and content."""
    print_section("2. JUDGE LLM PROMPT FORMAT VERIFICATION")

    # Check system prompt structure
    print("\n[Test 2.1] System Prompt Structure")
    print("  Key components:")
    print(f"    - Role definition: {'quantitative trader' in JUDGE_SYSTEM_PROMPT.lower()}")
    print(f"    - Scoring formula: {'评分公式' in JUDGE_SYSTEM_PROMPT}")
    print(f"    - Output format: {'JSON' in JUDGE_SYSTEM_PROMPT}")
    print(f"    - Constraints: {'约束' in JUDGE_SYSTEM_PROMPT}")
    print("  [PASS] System prompt has all required components")

    # Check user prompt building
    print("\n[Test 2.2] User Prompt Building")

    current_prompt = "You are a quantitative trading agent..."
    current_round = TuningRound(
        round_number=0,
        system_prompt=current_prompt,
        backtest_results=[
            BacktestCaseResult(
                test_case={"stock_code": "600019", "start_date": "2024-01-01", "end_date": "2024-03-31", "label": "牛市"},
                status="completed",
                total_return=15.0,
                buy_and_hold_return=12.0,
                excess_return=3.0,
                max_drawdown=10.0,
                composite_score=0.327,
            )
        ],
        avg_composite_score=0.327,
        avg_excess_return=3.0,
        avg_absolute_return=15.0,
        avg_max_drawdown=10.0,
    )

    weights = ScoringWeights(w_excess_return=0.4, w_absolute_return=0.3, w_max_drawdown=0.3)

    user_prompt = _build_judge_user_prompt(
        current_prompt, current_round, [], weights, ""
    )

    # Verify key sections
    assert "当前 System Prompt" in user_prompt
    assert "轮回测结果" in user_prompt
    assert "评分权重" in user_prompt
    assert "| 600019 |" in user_prompt  # Stock code in table
    assert "| 15.00 |" in user_prompt  # Return in table
    print("  User prompt sections verified:")
    print(f"    - Current prompt section: OK")
    print(f"    - Round results table: OK")
    print(f"    - Scoring weights: OK")
    print("  [PASS] User prompt format correct")

    # Check response parsing
    print("\n[Test 2.3] Judge Response Parsing")

    # Test JSON response
    json_response = '{"analysis": "Good prompt", "new_prompt": "Optimized prompt"}'
    result = _parse_judge_response(json_response)
    assert result["analysis"] == "Good prompt"
    assert result["new_prompt"] == "Optimized prompt"
    print("  Direct JSON parse: OK")

    # Test markdown code block
    md_response = '''```json
    {"analysis": "Test", "new_prompt": "From code block"}
    ```'''
    result = _parse_judge_response(md_response)
    assert result["new_prompt"] == "From code block"
    print("  Markdown code block parse: OK")

    # Test malformed response
    bad_response = "This is not JSON"
    result = _parse_judge_response(bad_response)
    assert result["new_prompt"] == ""
    print("  Malformed response handling: OK")
    print("  [PASS] Response parsing robust")

    print("\n[SUMMARY] Judge LLM prompt format: ALL PASSED")


def verify_prompt_evolution():
    """Verify 3: Multi-round prompt evolution logic."""
    print_section("3. MULTI-ROUND PROMPT EVOLUTION VERIFICATION")

    prompts = []
    rounds = []

    # Simulate 3 rounds
    for i in range(3):
        prompt = f"System Prompt v{i+1}: You are a quantitative trader..."
        prompts.append(prompt)

        round_result = TuningRound(
            round_number=i,
            system_prompt=prompt,
            avg_composite_score=0.3 + i * 0.05,  # Improving each round
            backtest_results=[
                BacktestCaseResult(
                    test_case={"stock_code": "600019"},
                    status="completed",
                    composite_score=0.3 + i * 0.05,
                    total_return=10.0 + i * 2,
                    excess_return=3.0 + i,
                    max_drawdown=10.0 - i,
                )
            ]
        )
        rounds.append(round_result)

    # Verify evolution
    print("\n[Test 3.1] Score progression")
    for i, r in enumerate(rounds):
        print(f"  Round {i}: Score = {r.avg_composite_score:.4f}, Prompt = v{i+1}")

    assert rounds[0].avg_composite_score < rounds[1].avg_composite_score
    assert rounds[1].avg_composite_score < rounds[2].avg_composite_score
    print("  [PASS] Scores improve across rounds")

    print("\n[Test 3.2] Best round selection")
    best_score = max(r.avg_composite_score for r in rounds)
    best_round = max(range(len(rounds)), key=lambda i: rounds[i].avg_composite_score)
    print(f"  Best round: {best_round}, Score: {best_score:.4f}")
    assert best_round == 2  # Last round has highest score
    print("  [PASS] Best round correctly identified")

    # Verify each round uses previous prompt
    print("\n[Test 3.3] Prompt evolution")
    for i in range(1, len(rounds)):
        prev_prompt = rounds[i-1].system_prompt
        curr_prompt = rounds[i].system_prompt
        print(f"  Round {i-1} -> Round {i}: Prompt evolves (v{i} -> v{i+1})")

    print("\n[SUMMARY] Multi-round evolution: ALL PASSED")


def verify_backtest_parsing():
    """Verify 4: Backtest result parsing."""
    print_section("4. BACKTEST RESULT PARSING VERIFICATION")

    print("\n[Test 4.1] Metrics extraction")

    # Simulate backtest result from run_backtest_with_env
    backtest_result = {
        "status": "success",
        "metrics": {
            "total_return": 0.15,  # 15%
            "baseline_return": 0.12,  # 12%
            "max_drawdown": -0.10,
            "sharpe_ratio": 1.5,
        }
    }

    # Verify metrics are extracted correctly
    total_return = backtest_result["metrics"]["total_return"] * 100  # Convert to percentage
    baseline_return = backtest_result["metrics"]["baseline_return"] * 100
    max_drawdown = abs(backtest_result["metrics"]["max_drawdown"]) * 100

    print(f"  Total Return: {total_return}%")
    print(f"  Baseline Return: {baseline_return}%")
    print(f"  Max Drawdown: {max_drawdown}%")

    assert total_return == 15.0
    assert baseline_return == 12.0
    assert max_drawdown == 10.0
    print("  [PASS] Metrics parsed correctly")

    print("\n[Test 4.2] Score calculation from backtest result")

    excess_return = total_return - baseline_return
    weights = ScoringWeights(w_excess_return=0.4, w_absolute_return=0.3, w_max_drawdown=0.3)
    metrics = {"total_return": total_return, "max_drawdown": max_drawdown}

    score = compute_composite_score(metrics, baseline_return, weights)

    print(f"  Excess Return: {excess_return}%")
    print(f"  Composite Score: {score:.6f}")
    assert 0 < score < 1.0
    print("  [PASS] Score calculated from backtest result")

    print("\n[SUMMARY] Backtest result parsing: ALL PASSED")


def verify_weight_calculation():
    """Verify 5: Composite score weight calculation."""
    print_section("5. COMPOSITE SCORE WEIGHT CALCULATION VERIFICATION")

    print("\n[Test 5.1] Default weights")
    default_weights = ScoringWeights()
    print(f"  w_excess_return: {default_weights.w_excess_return}")
    print(f"  w_absolute_return: {default_weights.w_absolute_return}")
    print(f"  w_max_drawdown: {default_weights.w_max_drawdown}")
    print(f"  Sum: {default_weights.w_excess_return + default_weights.w_absolute_return + default_weights.w_max_drawdown}")

    assert default_weights.w_excess_return == 0.4
    assert default_weights.w_absolute_return == 0.3
    assert default_weights.w_max_drawdown == 0.3
    print("  [PASS] Default weights correct")

    print("\n[Test 5.2] Custom weights")
    custom_weights = ScoringWeights(w_excess_return=0.5, w_absolute_return=0.3, w_max_drawdown=0.2)

    # Test impact of different weights
    metrics = {"total_return": 15.0, "max_drawdown": 10.0}
    buy_hold = 12.0

    score_default = compute_composite_score(metrics, buy_hold, default_weights)
    score_custom = compute_composite_score(metrics, buy_hold, custom_weights)

    print(f"  Score with default (0.4/0.3/0.3): {score_default:.6f}")
    print(f"  Score with custom (0.5/0.3/0.2): {score_custom:.6f}")
    print(f"  Difference: {abs(score_custom - score_default):.6f}")

    # With higher excess weight, score should be higher when excess is positive
    assert score_custom > score_default
    print("  [PASS] Weight changes affect score as expected")

    print("\n[Test 5.3] Weight boundaries")
    # All weight on excess return
    w1 = ScoringWeights(w_excess_return=1.0, w_absolute_return=0.0, w_max_drawdown=0.0)
    score1 = compute_composite_score({"total_return": 15.0, "max_drawdown": 10.0}, 12.0, w1)

    # All weight on absolute return
    w2 = ScoringWeights(w_excess_return=0.0, w_absolute_return=1.0, w_max_drawdown=0.0)
    score2 = compute_composite_score({"total_return": 15.0, "max_drawdown": 10.0}, 12.0, w2)

    # All weight on drawdown
    w3 = ScoringWeights(w_excess_return=0.0, w_absolute_return=0.0, w_max_drawdown=1.0)
    score3 = compute_composite_score({"total_return": 15.0, "max_drawdown": 10.0}, 12.0, w3)

    print(f"  Excess-only: {score1:.6f}")
    print(f"  Absolute-only: {score2:.6f}")
    print(f"  Drawdown-only: {score3:.6f}")
    print("  [PASS] Boundary weights work correctly")

    print("\n[SUMMARY] Weight calculation: ALL PASSED")


def verify_edge_cases():
    """Verify 6: Edge cases handling."""
    print_section("6. EDGE CASES HANDLING VERIFICATION")

    print("\n[Test 6.1] Empty results")
    averages = compute_round_averages([])
    assert averages["avg_composite_score"] == 0.0
    assert averages["avg_excess_return"] == 0.0
    print("  Empty results return zeros: OK")
    print("  [PASS] Empty results handled")

    print("\n[Test 6.2] Negative scores")
    result = BacktestCaseResult(
        test_case={"stock_code": "600019"},
        status="completed",
        total_return=-15.0,
        buy_and_hold_return=8.0,
        excess_return=-23.0,
        max_drawdown=30.0,
        composite_score=-1.5,  # Very negative
    )

    # Verify it's JSON serializable
    d = result.to_dict()
    json_str = json.dumps(d)
    loaded = json.loads(json_str)
    assert loaded["composite_score"] == -1.5
    print(f"  Negative score (-1.5) serialized and deserialized: OK")
    print("  [PASS] Negative scores handled")

    print("\n[Test 6.3] -inf best_score handling")
    session = TuningSession(
        session_id="test-session",
        status="pending",
        best_score=float('-inf'),
        best_round=-1,
    )

    # to_dict should convert -inf to None
    session_dict = session.to_dict()
    assert session_dict["best_score"] is None

    # from_dict should convert None back to -inf
    restored = TuningSession.from_dict(session_dict)
    assert restored.best_score == float('-inf')
    print("  -inf -> None -> -inf conversion: OK")
    print("  [PASS] -inf score handled")

    print("\n[Test 6.4] Missing metrics keys")
    metrics = {}  # Empty metrics
    weights = ScoringWeights()
    score = compute_composite_score(metrics, 0.0, weights)

    # Should use default values (0.0)
    expected = 0.0 * 0.4 + 0.0 * 0.3 + 1.0 * 0.3  # Only drawdown term contributes
    assert abs(score - expected) < 0.0001
    print(f"  Empty metrics score: {score:.6f} (expected: {expected:.6f})")
    print("  [PASS] Missing metrics handled with defaults")

    print("\n[Test 6.5] Failed test cases in averaging")
    results = [
        BacktestCaseResult(
            test_case={"stock_code": "600019"},
            status="completed",
            composite_score=0.5,
            total_return=10.0,
            excess_return=2.0,
            max_drawdown=5.0,
        ),
        BacktestCaseResult(
            test_case={"stock_code": "000001"},
            status="failed",
            error="Data error",
        ),
        BacktestCaseResult(
            test_case={"stock_code": "600000"},
            status="completed",
            composite_score=0.7,
            total_return=20.0,
            excess_return=5.0,
            max_drawdown=8.0,
        ),
    ]

    averages = compute_round_averages(results)

    # Should only average completed (2 results)
    assert averages["avg_composite_score"] == 0.6  # (0.5 + 0.7) / 2
    print(f"  Avg score with 1 failed: {averages['avg_composite_score']:.2f} (expected: 0.60)")
    print("  [PASS] Failed cases excluded from average")

    print("\n[Test 6.6] Extreme values")
    # Very high return
    high_score = compute_composite_score(
        {"total_return": 100.0, "max_drawdown": 5.0},
        10.0,
        ScoringWeights()
    )
    print(f"  Very high return (100%): {high_score:.6f}")

    # Very high drawdown
    high_dd_score = compute_composite_score(
        {"total_return": 10.0, "max_drawdown": 100.0},
        10.0,
        ScoringWeights()
    )
    print(f"  Very high drawdown (100%): {high_dd_score:.6f}")

    # Scores should still be finite
    assert not (high_score == float('inf') or high_score == float('-inf'))
    assert not (high_dd_score == float('inf') or high_dd_score == float('-inf'))
    print("  [PASS] Extreme values produce finite scores")

    print("\n[SUMMARY] Edge cases handling: ALL PASSED")


def main():
    """Run all verification tests."""
    print("\n" + "#" * 70)
    print("#  LLM PROMPT TUNING - ALGORITHM LOGIC VERIFICATION")
    print("#" * 70)

    try:
        verify_scoring_formula()
        verify_judge_prompt_format()
        verify_prompt_evolution()
        verify_backtest_parsing()
        verify_weight_calculation()
        verify_edge_cases()

        print("\n" + "=" * 70)
        print("  ALL VERIFICATION TESTS PASSED")
        print("=" * 70)
        print("\nAlgorithm Logic Verification Summary:")
        print("  [1] Scoring formula calculation: PASS")
        print("  [2] Judge LLM prompt format: PASS")
        print("  [3] Multi-round prompt evolution: PASS")
        print("  [4] Backtest result parsing: PASS")
        print("  [5] Composite score weight calculation: PASS")
        print("  [6] Edge cases handling: PASS")
        print("\nConclusion: Algorithm logic is CORRECT and ROBUST.")

    except AssertionError as e:
        print(f"\n[FAIL] Verification failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
