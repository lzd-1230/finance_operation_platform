"""
Tests for /api/training/model-profile endpoint.
"""

import sys
from pathlib import Path
import types

import pytest
import torch
from fastapi.testclient import TestClient

# Ensure backend package is importable
backend_dir = Path(__file__).parent.parent.parent.resolve()
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

# Optional dependency shim for test environment
if "sse_starlette" not in sys.modules:
    sse_starlette_stub = types.ModuleType("sse_starlette")

    class _EventSourceResponse:  # pragma: no cover - compatibility shim
        pass

    sse_starlette_stub.EventSourceResponse = _EventSourceResponse
    sys.modules["sse_starlette"] = sse_starlette_stub

from api.main import app


class DummyPolicy(torch.nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int = 16):
        super().__init__()
        self.actor_backbone = torch.nn.Linear(state_dim, hidden_dim)
        self.actor_mean_head = torch.nn.Linear(hidden_dim, 1)
        self.log_std = torch.nn.Parameter(torch.zeros(1))
        self.critic_backbone = torch.nn.Linear(state_dim, hidden_dim)
        self.critic_value_head = torch.nn.Linear(hidden_dim, 1)

    def actor_forward(self, state: torch.Tensor):
        features = self.actor_backbone(state.mean(dim=1))
        mean = torch.tanh(self.actor_mean_head(features))
        std = self.log_std.exp().expand_as(mean)
        return features, mean, std

    def critic_forward(self, state: torch.Tensor):
        features = self.critic_backbone(state.mean(dim=1))
        return self.critic_value_head(features)


class DummyAgent:
    def __init__(self, state_dim, training_config=None, model_config=None, device=None, continuous=True):
        self.policy = DummyPolicy(state_dim=state_dim, hidden_dim=16).to(device or torch.device("cpu"))


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def profile_payload():
    return {
        "architecture": "itransformer",
        "hidden_dim": 64,
        "dropout": 0.2,
        "residual_num_lstm": 5,
        "residual_num_fc": 5,
        "n_heads": 8,
        "d_ff": 128,
        "e_layers": 2,
        "seq_len": 10,
        "feature_dim": 9,
        "batch_size": 1,
        "warmup_iters": 1,
        "measure_iters": 3,
        "device": "cpu",
        "include_actor": True,
        "include_critic": True,
    }


def test_model_profile_route_exists_and_returns_required_fields(client, profile_payload, monkeypatch):
    monkeypatch.setattr("agents.ppo.PPOAgent", DummyAgent)

    response = client.post("/api/training/model-profile", json=profile_payload)
    assert response.status_code == 200

    data = response.json()
    assert data["architecture"] == "itransformer"
    assert data["device_used"] in ("cpu", "cuda")
    assert data["state_shape"]["seq_len"] == 10
    assert data["state_shape"]["feature_dim"] == 9

    params = data["parameter_count"]
    assert params["total"] > 0
    assert params["actor_total"] > 0
    assert params["critic_total"] > 0

    latency = data["latency_ms"]
    assert latency["actor"] is not None
    assert latency["critic"] is not None
    assert latency["actor_critic"] is not None
    assert latency["actor"]["mean"] >= 0


def test_model_profile_invalid_iters_rejected(client, profile_payload):
    profile_payload["measure_iters"] = 0
    response = client.post("/api/training/model-profile", json=profile_payload)
    assert response.status_code == 422


def test_model_profile_cuda_unavailable_rejected_when_forced_cuda(client, profile_payload, monkeypatch):
    monkeypatch.setattr("agents.ppo.PPOAgent", DummyAgent)
    monkeypatch.setattr("api.routes.training.torch.cuda.is_available", lambda: False)

    profile_payload["device"] = "cuda"
    response = client.post("/api/training/model-profile", json=profile_payload)
    assert response.status_code == 400
    assert "CUDA requested but not available" in response.json()["detail"]


def test_model_profile_breakdown_contains_actor_critic(client, profile_payload, monkeypatch):
    monkeypatch.setattr("agents.ppo.PPOAgent", DummyAgent)

    response = client.post("/api/training/model-profile", json=profile_payload)
    assert response.status_code == 200
    data = response.json()

    breakdown = data["parameter_count"]["breakdown"]
    assert "actor_backbone" in breakdown
    assert "critic_backbone" in breakdown
    assert data["parameter_count"]["shared_or_other_total"] >= 0


def test_model_profile_invalid_itransformer_head_divisibility(client, profile_payload):
    profile_payload["hidden_dim"] = 250
    profile_payload["n_heads"] = 8
    response = client.post("/api/training/model-profile", json=profile_payload)
    assert response.status_code == 400
    assert "must be divisible by n_heads" in response.json()["detail"]


def test_model_profile_rejects_when_actor_and_critic_both_disabled(client, profile_payload):
    profile_payload["include_actor"] = False
    profile_payload["include_critic"] = False
    response = client.post("/api/training/model-profile", json=profile_payload)
    assert response.status_code == 400
    assert "include_actor/include_critic" in response.json()["detail"]
