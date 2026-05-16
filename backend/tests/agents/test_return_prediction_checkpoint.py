import os
import sys

import torch

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
)

from models.networks import ContinuousActorCritic
from agents.ppo import PPOAgent
from core.config import ModelConfig, ReturnPredictionConfig


def test_actor_state_dict_round_trips_return_prediction_head():
    source = ContinuousActorCritic(
        state_dim=8,
        hidden_dim=16,
        num_residual_lstm=1,
        num_residual_fc=1,
        dropout=0.0,
        architecture="lstm_base",
        use_return_prediction=True,
        return_pred_horizons=(20, -20),
    )
    target = ContinuousActorCritic(
        state_dim=8,
        hidden_dim=16,
        num_residual_lstm=1,
        num_residual_fc=1,
        dropout=0.0,
        architecture="lstm_base",
        use_return_prediction=True,
        return_pred_horizons=(20, -20),
    )

    with torch.no_grad():
        for param in source.return_pred_head.parameters():
            param.fill_(0.123)
        for param in target.return_pred_head.parameters():
            param.fill_(-0.456)

    actor_state = source.actor_state_dict()

    assert "return_pred_head" in actor_state
    target.load_actor_state_dict(actor_state)

    for source_param, target_param in zip(
        source.return_pred_head.parameters(),
        target.return_pred_head.parameters(),
    ):
        assert torch.allclose(source_param, target_param)


def test_actor_state_dict_can_skip_return_prediction_head():
    source = ContinuousActorCritic(
        state_dim=8,
        hidden_dim=16,
        num_residual_lstm=1,
        num_residual_fc=1,
        dropout=0.0,
        architecture="lstm_base",
        use_return_prediction=True,
        return_pred_horizons=(20, -20),
    )
    target = ContinuousActorCritic(
        state_dim=8,
        hidden_dim=16,
        num_residual_lstm=1,
        num_residual_fc=1,
        dropout=0.0,
        architecture="lstm_base",
        use_return_prediction=True,
        return_pred_horizons=(20, -20),
    )

    with torch.no_grad():
        for param in source.actor_mean_head.parameters():
            param.fill_(0.123)
        for param in source.return_pred_head.parameters():
            param.fill_(0.456)
        for param in target.actor_mean_head.parameters():
            param.fill_(-0.111)
        for param in target.return_pred_head.parameters():
            param.fill_(-0.222)

    target.load_actor_state_dict(
        source.actor_state_dict(),
        reset_return_pred_head=True,
    )

    for source_param, target_param in zip(
        source.actor_mean_head.parameters(),
        target.actor_mean_head.parameters(),
    ):
        assert torch.allclose(source_param, target_param)
    for source_param, target_param in zip(
        source.return_pred_head.parameters(),
        target.return_pred_head.parameters(),
    ):
        assert not torch.allclose(source_param, target_param)


def test_ppo_checkpoint_records_return_prediction_config(tmp_path):
    return_prediction = ReturnPredictionConfig(enabled=True, horizons=(20, -20))
    model_config = ModelConfig(
        hidden_dim=16,
        residual_num_lstm=1,
        residual_num_fc=1,
        dropout=0.0,
    )
    agent = PPOAgent(
        state_dim=8,
        model_config=model_config,
        continuous=True,
        device=torch.device("cpu"),
        return_prediction_config=return_prediction,
    )

    checkpoint_path = tmp_path / "agent.pth"
    agent.save(str(checkpoint_path))

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_config_dict = PPOAgent.load_config_from_checkpoint(str(checkpoint_path))

    assert "return_pred_head" in checkpoint["actor_state_dict"]
    assert model_config_dict["use_return_prediction"] is True
    assert model_config_dict["return_prediction_config"]["enabled"] is True
    assert tuple(model_config_dict["return_prediction_config"]["horizons"]) == (20, -20)

    restored_config = PPOAgent.return_prediction_config_from_checkpoint(model_config_dict)
    assert restored_config is not None
    assert restored_config.enabled is True
    assert restored_config.horizons == (20, -20)
