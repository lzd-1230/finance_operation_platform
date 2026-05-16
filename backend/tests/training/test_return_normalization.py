import torch

from core.config import TrainingConfig
from training.normalization import RunningMeanStd, normalize_returns_for_value_loss


def test_training_config_return_normalization_defaults_are_disabled():
    config = TrainingConfig()

    assert config.normalize_returns is False
    assert config.return_normalization_mode == "std"
    assert config.return_normalization_clip == 10.0


def test_running_mean_std_std_mode_scales_returns_without_recentering():
    rms = RunningMeanStd()
    returns = torch.tensor([10.0, 20.0, 30.0])

    normalized, stats = normalize_returns_for_value_loss(
        returns,
        enabled=True,
        rms=rms,
        mode="std",
        clip=10.0,
    )

    assert torch.all(normalized.abs() < returns.abs())
    assert normalized.mean() > 0
    assert stats["return_norm_enabled"] == 1.0
    assert stats["raw_return_mean"] == 20.0
    assert stats["return_rms_std"] > 0.0


def test_running_mean_std_state_roundtrip_preserves_normalization():
    rms = RunningMeanStd()
    returns = torch.tensor([5.0, 15.0, 25.0])
    first, _ = normalize_returns_for_value_loss(
        returns,
        enabled=True,
        rms=rms,
        mode="std",
        clip=10.0,
    )

    restored = RunningMeanStd()
    restored.load_state_dict(rms.state_dict())
    second, _ = normalize_returns_for_value_loss(
        returns,
        enabled=True,
        rms=restored,
        mode="std",
        clip=10.0,
        update=False,
    )

    assert torch.allclose(first, second)

