"""
LLM Agent initialization regression tests.

Tests to verify LLMAgent is properly initialized and can handle edge cases.
"""

import pytest
import sys
import os
import json

# 添加项目根目录到 sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from unittest.mock import MagicMock, patch
import numpy as np

from backend.agents.llm_agent import LLMAgent
from backend.core.config import LLMConfig


class TestLLMAgentInitialization:
    """Tests for LLMAgent proper initialization."""

    def test_total_steps_initialized_at_creation(self):
        """Verify total_steps is initialized when LLMAgent is created."""
        agent = LLMAgent(
            state_dim=10,
            action_dim=1,
            llm_config=LLMConfig()
        )

        # total_steps should be initialized
        assert hasattr(agent, 'total_steps')
        assert agent.total_steps == 0

    def test_total_updates_initialized_at_creation(self):
        """Verify total_updates is initialized when LLMAgent is created."""
        agent = LLMAgent(
            state_dim=10,
            action_dim=1,
            llm_config=LLMConfig()
        )

        # total_updates should be initialized
        assert hasattr(agent, 'total_updates')
        assert agent.total_updates == 0

    def test_all_required_attributes_initialized(self):
        """Verify all required tracking attributes are initialized."""
        agent = LLMAgent(
            state_dim=10,
            action_dim=1,
            llm_config=LLMConfig()
        )

        # Check all tracking attributes
        required_attrs = [
            'total_steps',
            'total_updates',
            'state_dim',
            'action_dim',
            'config',
            'client',
            'prompt_builder',
            '_action_history',
        ]

        for attr in required_attrs:
            assert hasattr(agent, attr), f"Missing attribute: {attr}"

    def test_agent_without_calling_set_cancel_check(self):
        """Verify agent works without calling set_cancel_check."""
        agent = LLMAgent(
            state_dim=10,
            action_dim=1,
            llm_config=LLMConfig()
        )

        # Even without set_cancel_check, total_steps should exist
        assert agent.total_steps == 0

        # _log should work even without callback set
        agent._log("test", "test message")

    def test_action_history_initialized(self):
        """Verify action_history is properly initialized as empty list."""
        agent = LLMAgent(
            state_dim=10,
            action_dim=1,
            llm_config=LLMConfig()
        )

        assert hasattr(agent, '_action_history')
        assert isinstance(agent._action_history, list)
        assert len(agent._action_history) == 0


class TestLLMAgentStats:
    """Tests for LLMAgent stats and serialization."""

    def test_get_stats_returns_total_steps(self):
        """Verify get_stats includes total_steps."""
        agent = LLMAgent(
            state_dim=10,
            action_dim=1,
            llm_config=LLMConfig()
        )

        stats = agent.get_stats()

        assert 'total_steps' in stats
        assert stats['total_steps'] == 0

    def test_get_stats_returns_total_updates(self):
        """Verify get_stats includes total_updates."""
        agent = LLMAgent(
            state_dim=10,
            action_dim=1,
            llm_config=LLMConfig()
        )

        stats = agent.get_stats()

        assert 'total_updates' in stats
        assert stats['total_updates'] == 0

    def test_stats_serializable_to_json(self):
        """Verify get_stats result can be serialized to JSON."""
        agent = LLMAgent(
            state_dim=10,
            action_dim=1,
            llm_config=LLMConfig()
        )

        stats = agent.get_stats()

        # Should not raise exception
        json_str = json.dumps(stats)
        assert isinstance(json_str, str)

        # Should be deserializable
        loaded = json.loads(json_str)
        assert loaded['total_steps'] == 0
        assert loaded['total_updates'] == 0


class TestLLMAgentSaveLoad:
    """Tests for LLMAgent save/load functionality."""

    def test_save_includes_total_steps(self, tmp_path):
        """Verify save includes total_steps in checkpoint."""
        agent = LLMAgent(
            state_dim=10,
            action_dim=1,
            llm_config=LLMConfig()
        )

        # Set some steps
        agent.total_steps = 42

        checkpoint_path = tmp_path / "llm_agent.json"
        agent.save(str(checkpoint_path))

        # Verify file contains total_steps (use UTF-8 encoding)
        with open(checkpoint_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        assert 'total_steps' in data
        assert data['total_steps'] == 42

    def test_load_restores_total_steps(self, tmp_path):
        """Verify load restores total_steps from checkpoint."""
        # Create and save agent
        agent = LLMAgent(
            state_dim=10,
            action_dim=1,
            llm_config=LLMConfig()
        )
        agent.total_steps = 123

        checkpoint_path = tmp_path / "llm_agent.json"
        agent.save(str(checkpoint_path))

        # Load into new agent
        agent2 = LLMAgent(state_dim=10, action_dim=1)
        agent2.load(str(checkpoint_path))

        assert agent2.total_steps == 123


class TestLLMAgentLogCallback:
    """Tests for _log callback with total_steps."""

    def test_log_uses_total_steps(self):
        """Verify _log uses agent's total_steps when step_id is None."""
        agent = LLMAgent(
            state_dim=10,
            action_dim=1,
            llm_config=LLMConfig()
        )

        # Track what step_id was used
        logged_step_ids = []

        def mock_callback(log_type, content, step_id):
            logged_step_ids.append(step_id)

        agent.set_log_callback(mock_callback)

        # Set total_steps
        agent.total_steps = 5

        # Call _log without step_id
        agent._log("test", "message")

        # Should use agent's total_steps
        assert len(logged_step_ids) == 1
        assert logged_step_ids[0] == 5

    def test_log_uses_provided_step_id(self):
        """Verify _log uses provided step_id when given."""
        agent = LLMAgent(
            state_dim=10,
            action_dim=1,
            llm_config=LLMConfig()
        )

        logged_step_ids = []

        def mock_callback(log_type, content, step_id):
            logged_step_ids.append(step_id)

        agent.set_log_callback(mock_callback)

        # Call _log with explicit step_id
        agent._log("test", "message", step_id=99)

        # Should use provided step_id
        assert len(logged_step_ids) == 1
        assert logged_step_ids[0] == 99

    def test_log_without_callback_no_error(self):
        """Verify _log doesn't crash when callback not set."""
        agent = LLMAgent(
            state_dim=10,
            action_dim=1,
            llm_config=LLMConfig()
        )

        # Should not raise
        agent._log("test", "message")


class TestLLMAgentSelectAction:
    """Tests for select_action total_steps increment."""

    def test_select_action_increments_total_steps(self):
        """Verify select_action increments total_steps."""
        agent = LLMAgent(
            state_dim=10,
            action_dim=1,
            llm_config=LLMConfig(api_key="test")
        )

        # Mock the client to avoid actual LLM call
        with patch.object(agent.client, 'get_trading_action', return_value=(0.0, "test")):
            # Use non-zero prices to avoid division by zero in build_simple_prompt
            state = np.ones((10, 10)) * 100.0  # Non-zero prices
            agent.set_env_context(
                env=None,
                info={'balance': 100000, 'stock_owned': 0, 'current_price': 100.0}
            )

            initial_steps = agent.total_steps
            agent.select_action(state)

            assert agent.total_steps == initial_steps + 1

    def test_select_action_streaming_increments_total_steps(self):
        """Verify select_action_streaming increments total_steps."""
        agent = LLMAgent(
            state_dim=10,
            action_dim=1,
            llm_config=LLMConfig(api_key="test")
        )

        # Mock the client to avoid actual LLM call
        with patch.object(agent.client, 'stream_trading_action', return_value=(0.0, "test")):
            # Use non-zero prices to avoid division by zero in build_simple_prompt
            state = np.ones((10, 10)) * 100.0  # Non-zero prices
            agent.set_env_context(
                env=None,
                info={'balance': 100000, 'stock_owned': 0, 'current_price': 100.0}
            )

            initial_steps = agent.total_steps
            agent.select_action_streaming(state)

            assert agent.total_steps == initial_steps + 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
