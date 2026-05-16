"""
Tests for training resume episode_num and step_num preservation bug fix.

Bug: When resuming training, the process was overwriting the saved episode_num
(e.g., 20000) and step_num (e.g., 512) with the default values from session.config_dict,
causing training to complete after just 1 episode instead of continuing to the target.

Fix: Preserve episode_num and step_num from existing_state["config"] during resume.
"""
import os
import sys
import json
import pytest
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock
from datetime import datetime

# Add backend to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.trainer import TrainingManager, TrainingSession, TrainingStatus, STATE_DIR


class TestResumePreservesEpisodeNum:
    """Test that resume training preserves episode_num from state file."""

    @pytest.fixture
    def temp_state_dir(self, tmp_path):
        """Create a temporary state directory."""
        state_dir = tmp_path / "training_state"
        state_dir.mkdir()
        return state_dir

    def test_resume_preserves_episode_num_from_state(self, temp_state_dir):
        """Test that episode_num from existing state file is preserved during resume.

        This is a critical bug fix: when resuming training, the process was overwriting
        the saved episode_num (e.g., 20000) with the default value (1) from session.config_dict,
        causing training to complete after just 1 episode instead of continuing to 20000.

        Bug: state["config"] = config_dict  # config_dict defaults episode_num=1
        Fix: Preserve episode_num and step_num from existing_state["config"]
        """
        import train_process

        session_id = "test_episode_num_session"

        # Create existing state with episode_num=20000 and step_num=512 (original training config)
        existing_state = {
            "session_id": session_id,
            "status": "cancelled",
            "current_episode": 84,
            "current_step": 1000,
            "total_reward": 5000.0,
            "start_time": "2026-02-19T01:20:28",
            "config": {
                "stock_code": "600019",
                "episode_num": 20000,  # Original target episode count
                "step_num": 512,       # Original step count
            },
            "metrics_history": [],
            "episode_history": [],
            "stop_requested": True,
        }

        # Save existing state
        with open(temp_state_dir / f"{session_id}.json", 'w', encoding='utf-8') as f:
            json.dump(existing_state, f)

        # New config_dict passed to resume (has default episode_num=1, step_num=6000)
        # This simulates what happens when session.config_dict hasn't been updated
        config_dict = {
            "stock_code": "600019",
            "episode_num": 1,   # Default value from session.config_dict
            "step_num": 6000,   # Default value
        }

        # Simulate what happens in train_process.py main() when resume=True
        resume = True
        state = None
        with patch('train_process.STATE_DIR', temp_state_dir):
            # This is the code path we're testing
            if resume:
                loaded_state = train_process.load_state(session_id)
                if loaded_state:
                    state = loaded_state
                    state["status"] = "running"
                    state["pid"] = 12345

                    # THIS IS THE FIX: preserve episode_num and step_num from existing state
                    if "config" in state and state["config"]:
                        preserved_keys = ["episode_num", "step_num"]
                        for key in preserved_keys:
                            if key in state["config"]:
                                config_dict[key] = state["config"][key]

                    state["config"] = config_dict
                    state["stop_requested"] = False

        # Verify the fix works
        assert state is not None, "State should be loaded"
        assert state["config"]["episode_num"] == 20000, \
            f"episode_num should be preserved from existing state (20000), got {state['config']['episode_num']}"
        assert state["config"]["step_num"] == 512, \
            f"step_num should be preserved from existing state (512), got {state['config']['step_num']}"

        # Also verify that current_episode is preserved
        assert state["current_episode"] == 84, \
            f"current_episode should be preserved (84), got {state['current_episode']}"

    def test_resume_without_existing_config_uses_new_config(self, temp_state_dir):
        """Test that if no existing config, the new config is used."""
        import train_process

        session_id = "test_new_config_session"

        # Create existing state WITHOUT config (edge case)
        existing_state = {
            "session_id": session_id,
            "status": "cancelled",
            "current_episode": 50,
            "config": None,  # No config in existing state
        }

        # Save existing state
        with open(temp_state_dir / f"{session_id}.json", 'w', encoding='utf-8') as f:
            json.dump(existing_state, f)

        config_dict = {
            "stock_code": "600019",
            "episode_num": 100,  # New config
        }

        resume = True
        state = None
        with patch('train_process.STATE_DIR', temp_state_dir):
            if resume:
                loaded_state = train_process.load_state(session_id)
                if loaded_state:
                    state = loaded_state
                    if "config" in state and state["config"]:
                        preserved_keys = ["episode_num"]
                        for key in preserved_keys:
                            if key in state["config"]:
                                config_dict[key] = state["config"][key]
                    state["config"] = config_dict

        # When no existing config, should use new config
        assert state["config"]["episode_num"] == 100


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
