"""
Scoring module for Prompt Tuning.

Computes composite scores from backtest results using configurable weights.

Formula:
    score = excess_return × w1 + absolute_return × w2 + (1 - |max_drawdown|) × w3

Where:
    - excess_return = total_return - buy_and_hold_return
    - absolute_return = total_return (as percentage, e.g. 5.2 means 5.2%)
    - max_drawdown = maximum drawdown percentage (e.g. 12.5 means 12.5%)
"""

from .models import ScoringWeights


def compute_composite_score(
    metrics: dict,
    buy_hold_return: float,
    weights: ScoringWeights,
) -> float:
    """
    Compute composite score from backtest metrics.

    Args:
        metrics: Backtest metrics dict from run_backtest_with_env().
                 Expected keys: total_return, max_drawdown
        buy_hold_return: Buy & hold baseline return percentage
        weights: ScoringWeights with w_excess_return, w_absolute_return, w_max_drawdown

    Returns:
        Composite score (higher is better)
    """
    total_return = metrics.get("total_return", 0.0)
    max_drawdown = metrics.get("max_drawdown", 0.0)

    # excess_return = strategy return - buy & hold return (both in %)
    excess_return = total_return - buy_hold_return

    # Normalize returns to fractions for scoring (divide by 100)
    excess_frac = excess_return / 100.0
    absolute_frac = total_return / 100.0
    drawdown_frac = max_drawdown / 100.0

    score = (
        excess_frac * weights.w_excess_return
        + absolute_frac * weights.w_absolute_return
        + (1.0 - abs(drawdown_frac)) * weights.w_max_drawdown
    )

    return round(score, 6)


def compute_round_averages(case_results: list) -> dict:
    """
    Compute average metrics across all completed test cases in a round.

    Args:
        case_results: List of BacktestCaseResult objects

    Returns:
        Dict with avg_composite_score, avg_excess_return,
        avg_absolute_return, avg_max_drawdown
    """
    completed = [r for r in case_results if r.status == "completed"]
    if not completed:
        return {
            "avg_composite_score": 0.0,
            "avg_excess_return": 0.0,
            "avg_absolute_return": 0.0,
            "avg_max_drawdown": 0.0,
        }

    n = len(completed)
    return {
        "avg_composite_score": round(sum(r.composite_score for r in completed) / n, 6),
        "avg_excess_return": round(sum(r.excess_return for r in completed) / n, 4),
        "avg_absolute_return": round(sum(r.total_return for r in completed) / n, 4),
        "avg_max_drawdown": round(sum(r.max_drawdown for r in completed) / n, 4),
    }
