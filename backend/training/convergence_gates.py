"""Convergence gates for single-stock RL evaluation results."""

from __future__ import annotations

from typing import Dict, List, Mapping


DEFAULT_THRESHOLDS = {
    "min_trades": 1.0,
    "min_excess_return": 0.0,
    "max_drawdown": 20.0,
    "max_neutral_prediction_rate": 0.85,
    "min_critic_explained_variance": 0.05,
}


def _as_float(metrics: Mapping[str, object], key: str, default: float = 0.0) -> float:
    try:
        return float(metrics.get(key, default))
    except (TypeError, ValueError):
        return default


def evaluate_single_rl_gates(
    metrics: Mapping[str, object],
    thresholds: Mapping[str, float] | None = None,
) -> Dict[str, object]:
    """Return a pass/fail verdict for a single-stock RL policy snapshot."""
    limits = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        limits.update({key: float(value) for key, value in thresholds.items()})

    reasons: List[str] = []
    if _as_float(metrics, "trades") < limits["min_trades"]:
        reasons.append("zero_trade_policy")
    if _as_float(metrics, "excess_return") <= limits["min_excess_return"]:
        reasons.append("non_positive_excess_return")
    if _as_float(metrics, "max_drawdown") > limits["max_drawdown"]:
        reasons.append("drawdown_too_high")
    if _as_float(metrics, "neutral_prediction_rate") > limits["max_neutral_prediction_rate"]:
        reasons.append("neutral_prediction_collapse")
    if _as_float(metrics, "critic_explained_variance") < limits["min_critic_explained_variance"]:
        reasons.append("critic_not_learning")

    return {
        "passed": not reasons,
        "reasons": reasons,
        "metrics": dict(metrics),
        "thresholds": limits,
    }
