from training.convergence_gates import evaluate_single_rl_gates


def test_rejects_zero_trade_policy():
    verdict = evaluate_single_rl_gates(
        {
            "trades": 0,
            "excess_return": 2.0,
            "max_drawdown": 5.0,
            "neutral_prediction_rate": 0.4,
            "critic_explained_variance": 0.2,
        }
    )

    assert not verdict["passed"]
    assert "zero_trade_policy" in verdict["reasons"]


def test_rejects_neutral_collapse():
    verdict = evaluate_single_rl_gates(
        {
            "trades": 5,
            "excess_return": 2.0,
            "max_drawdown": 5.0,
            "neutral_prediction_rate": 0.96,
            "critic_explained_variance": 0.2,
        }
    )

    assert not verdict["passed"]
    assert "neutral_prediction_collapse" in verdict["reasons"]


def test_rejects_non_positive_excess_return():
    verdict = evaluate_single_rl_gates(
        {
            "trades": 3,
            "excess_return": -0.1,
            "max_drawdown": 5.0,
            "neutral_prediction_rate": 0.5,
            "critic_explained_variance": 0.2,
        }
    )

    assert not verdict["passed"]
    assert "non_positive_excess_return" in verdict["reasons"]


def test_accepts_policy_that_passes_minimum_behavior_and_alpha():
    verdict = evaluate_single_rl_gates(
        {
            "trades": 4,
            "excess_return": 1.5,
            "max_drawdown": 8.0,
            "neutral_prediction_rate": 0.65,
            "critic_explained_variance": 0.15,
        }
    )

    assert verdict["passed"]
    assert verdict["reasons"] == []
