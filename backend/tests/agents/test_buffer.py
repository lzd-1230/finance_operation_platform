"""
Unit tests for agents.buffer.RolloutBuffer.
"""

import pytest
import sys
import os

# 添加项目根目录到 sys.path
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

import torch
import numpy as np
from agents.buffer import RolloutBuffer


class TestRolloutBuffer:
    """Tests for RolloutBuffer class."""

    def test_init_basic_buffer(self):
        """Test basic buffer initialization."""
        buffer = RolloutBuffer()

        assert buffer.num_reward_components == 0
        assert buffer.store_return_targets is False
        assert len(buffer.states) == 0
        assert len(buffer.actions) == 0
        assert len(buffer.logprobs) == 0
        assert len(buffer.rewards) == 0
        assert len(buffer.state_values) == 0
        assert len(buffer.is_terminals) == 0
        assert len(buffer.reward_components) == 0
        assert len(buffer.return_targets) == 0
        assert len(buffer.return_masks) == 0

    def test_init_mhv_buffer(self):
        """Test MHV buffer initialization."""
        buffer = RolloutBuffer(num_reward_components=5)

        assert buffer.num_reward_components == 5
        assert len(buffer.reward_components) == 0

    def test_init_return_prediction_buffer(self):
        """Test Return Prediction buffer initialization."""
        buffer = RolloutBuffer(store_return_targets=True)

        assert buffer.store_return_targets is True
        assert len(buffer.return_targets) == 0
        assert len(buffer.return_masks) == 0

    def test_add_single_transition(self):
        """Test adding a single transition."""
        buffer = RolloutBuffer()
        device = torch.device("cpu")

        state = torch.randn(10, 32).to(device)
        action = torch.randn(1).to(device)
        logprob = torch.randn(1).to(device)
        reward = 1.5
        state_value = torch.randn(1).to(device)
        is_terminal = False

        buffer.add(state, action, logprob, reward, state_value, is_terminal)

        assert len(buffer) == 1
        assert torch.equal(buffer.states[0], state)
        assert torch.equal(buffer.actions[0], action)
        assert torch.equal(buffer.logprobs[0], logprob)
        assert buffer.rewards[0] == reward
        assert torch.equal(buffer.state_values[0], state_value)
        assert buffer.is_terminals[0] == is_terminal

    def test_add_with_mhv(self):
        """Test adding transition with MHV reward components."""
        buffer = RolloutBuffer(num_reward_components=3)
        device = torch.device("cpu")

        state = torch.randn(10, 32).to(device)
        action = torch.randn(1).to(device)
        logprob = torch.randn(1).to(device)
        reward = 2.0
        state_value = torch.randn(1).to(device)
        is_terminal = False
        reward_components = np.array([0.5, 0.8, 0.7])

        buffer.add(
            state,
            action,
            logprob,
            reward,
            state_value,
            is_terminal,
            reward_components=reward_components,
        )

        assert len(buffer) == 1
        assert np.array_equal(buffer.reward_components[0], reward_components)

    def test_add_with_return_targets(self):
        """Test adding transition with return prediction targets."""
        buffer = RolloutBuffer(store_return_targets=True)
        device = torch.device("cpu")

        state = torch.randn(10, 32).to(device)
        action = torch.randn(1).to(device)
        logprob = torch.randn(1).to(device)
        reward = 1.0
        state_value = torch.randn(1).to(device)
        is_terminal = False
        return_targets = np.array([1.0, 0.0, 0.0])
        return_masks = np.array([1.0, 1.0, 0.0])

        buffer.add(
            state,
            action,
            logprob,
            reward,
            state_value,
            is_terminal,
            return_targets=return_targets,
            return_masks=return_masks,
        )

        assert len(buffer) == 1
        assert np.array_equal(buffer.return_targets[0], return_targets)
        assert np.array_equal(buffer.return_masks[0], return_masks)

    def test_add_auto_mask_generation(self):
        """Test auto-generating return masks when not provided."""
        buffer = RolloutBuffer(store_return_targets=True)
        device = torch.device("cpu")

        state = torch.randn(10, 32).to(device)
        action = torch.randn(1).to(device)
        logprob = torch.randn(1).to(device)
        reward = 1.0
        state_value = torch.randn(1).to(device)
        is_terminal = False
        return_targets = np.array([1.0, 0.0, 0.0])

        buffer.add(
            state,
            action,
            logprob,
            reward,
            state_value,
            is_terminal,
            return_targets=return_targets,
        )

        assert np.array_equal(buffer.return_masks[0], np.ones_like(return_targets))

    def test_clear(self):
        """Test clearing buffer."""
        buffer = RolloutBuffer()
        device = torch.device("cpu")

        # Add some transitions
        for _ in range(5):
            state = torch.randn(10, 32).to(device)
            action = torch.randn(1).to(device)
            logprob = torch.randn(1).to(device)
            reward = 1.0
            state_value = torch.randn(1).to(device)
            is_terminal = False
            buffer.add(state, action, logprob, reward, state_value, is_terminal)

        assert len(buffer) == 5

        buffer.clear()

        assert len(buffer) == 0
        assert len(buffer.states) == 0
        assert len(buffer.actions) == 0
        assert len(buffer.rewards) == 0

    def test_len(self):
        """Test __len__ method."""
        buffer = RolloutBuffer()
        device = torch.device("cpu")

        assert len(buffer) == 0

        for i in range(1, 6):
            state = torch.randn(10, 32).to(device)
            action = torch.randn(1).to(device)
            logprob = torch.randn(1).to(device)
            reward = 1.0
            state_value = torch.randn(1).to(device)
            is_terminal = False
            buffer.add(state, action, logprob, reward, state_value, is_terminal)
            assert len(buffer) == i

    def test_get_tensors(self):
        """Test converting stored data to tensors."""
        buffer = RolloutBuffer()
        device = torch.device("cpu")

        # Add 3 transitions (states are 3D with squeeze)
        for _ in range(3):
            state = torch.randn(1, 10, 32).to(device)
            action = torch.randn(1, 1).to(device)
            logprob = torch.randn(1, 1).to(device)
            reward = 1.0
            state_value = torch.randn(1, 1).to(device)
            is_terminal = False
            buffer.add(state, action, logprob, reward, state_value, is_terminal)

        states, actions, logprobs, state_values = buffer.get_tensors(device)

        assert states.shape == (3, 10, 32)
        assert actions.shape == (3,)
        assert logprobs.shape == (3,)
        assert state_values.shape == (3,)
        assert states.device == device

    def test_compute_returns_no_termination(self):
        """Test computing returns without termination."""
        buffer = RolloutBuffer()
        device = torch.device("cpu")
        gamma = 0.99

        rewards = [1.0, 2.0, 3.0]

        for reward in rewards:
            buffer.add(
                torch.randn(10, 32).to(device),
                torch.randn(1).to(device),
                torch.randn(1).to(device),
                reward,
                torch.randn(1).to(device),
                False,
            )

        returns = buffer.compute_returns(gamma, device)

        # Returns are computed from last to first:
        # returns[2] = rewards[2] = 3.0
        # returns[1] = rewards[1] + gamma * returns[2] = 2.0 + 0.99 * 3.0 = 4.97
        # returns[0] = rewards[0] + gamma * returns[1] = 1.0 + 0.99 * 4.97 ≈ 5.92
        expected_returns = [
            rewards[0] + gamma * (rewards[1] + gamma * rewards[2]),
            rewards[1] + gamma * rewards[2],
            rewards[2],
        ]

        assert torch.allclose(
            returns, torch.tensor(expected_returns, dtype=torch.float32)
        )

    def test_compute_returns_with_termination(self):
        """Test computing returns with episode termination."""
        buffer = RolloutBuffer()
        device = torch.device("cpu")
        gamma = 0.99

        rewards = [1.0, 2.0, 3.0, 4.0, 5.0]
        terminals = [False, False, True, False, False]

        for reward, is_terminal in zip(rewards, terminals):
            buffer.add(
                torch.randn(10, 32).to(device),
                torch.randn(1).to(device),
                torch.randn(1).to(device),
                reward,
                torch.randn(1).to(device),
                is_terminal,
            )

        returns = buffer.compute_returns(gamma, device)

        # After termination at index 2, discounted_reward resets
        # Index 4: 5.0
        # Index 3: 4.0 + 0.99 * 5.0
        # Index 2: 3.0 (terminal, resets)
        # Index 1: 2.0 + 0.99 * 3.0
        # Index 0: 1.0 + 0.99 * (2.0 + 0.99 * 3.0)

        assert returns[4].item() == pytest.approx(5.0)
        assert returns[3].item() == pytest.approx(4.0 + gamma * 5.0)
        assert returns[2].item() == pytest.approx(3.0)
        assert returns[1].item() == pytest.approx(2.0 + gamma * 3.0)
        assert returns[0].item() == pytest.approx(1.0 + gamma * (2.0 + gamma * 3.0))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
