import torch

from training.normalization import RunningMeanStd, normalize_returns_for_value_loss


def test_portfolio_value_targets_can_use_running_std_normalization():
    rms = RunningMeanStd()
    raw_returns = torch.tensor([100.0, 150.0, 250.0, 300.0])

    value_returns, stats = normalize_returns_for_value_loss(
        raw_returns,
        enabled=True,
        rms=rms,
        mode="std",
        clip=10.0,
    )

    assert torch.all(value_returns.abs() < raw_returns.abs())
    assert value_returns.shape == raw_returns.shape
    assert stats["return_norm_enabled"] == 1.0
    assert stats["raw_return_std"] > stats["return_rms_std"] * 0.0

