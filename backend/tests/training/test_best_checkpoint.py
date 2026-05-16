import os
import sys


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_best_checkpoint_waits_for_full_window_and_interval():
    import train_process

    history = [{"total_reward": 100.0} for _ in range(49)]
    should_save, stats = train_process._should_save_best_checkpoint(
        history,
        best_metadata=None,
        reward_window=50,
        check_interval=20,
    )
    assert should_save is False
    assert stats["reason"] == "insufficient_history"

    history.append({"total_reward": 100.0})
    should_save, stats = train_process._should_save_best_checkpoint(
        history,
        best_metadata=None,
        reward_window=50,
        check_interval=20,
    )
    assert should_save is False
    assert stats["reason"] == "not_check_interval"


def test_best_checkpoint_saves_when_rolling_mean_improves():
    import train_process

    history = [{"total_reward": float(i)} for i in range(60)]
    should_save, stats = train_process._should_save_best_checkpoint(
        history,
        best_metadata={"reward_mean_50": 20.0},
        reward_window=50,
        check_interval=20,
    )

    assert should_save is True
    assert stats["episode_count"] == 60
    assert stats["reward_mean_50"] == sum(range(10, 60)) / 50
    assert stats["previous_best_reward_mean_50"] == 20.0


def test_best_checkpoint_skips_when_rolling_mean_does_not_improve():
    import train_process

    history = [{"total_reward": 10.0} for _ in range(60)]
    should_save, stats = train_process._should_save_best_checkpoint(
        history,
        best_metadata={"best_reward_mean_50": 11.0},
        reward_window=50,
        check_interval=20,
    )

    assert should_save is False
    assert stats["reason"] == "not_improved"
    assert stats["previous_best_reward_mean_50"] == 11.0
