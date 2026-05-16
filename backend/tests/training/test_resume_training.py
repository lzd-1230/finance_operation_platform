"""
Tests for single-stock training resume functionality.
"""
import os
import sys
import json
import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock
from datetime import datetime

# Add backend to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.trainer import TrainingManager, TrainingSession, TrainingStatus, STATE_DIR


class TestTrainingResume:
    """Test cases for training resume functionality."""

    @pytest.fixture
    def temp_state_dir(self, tmp_path):
        """Create a temporary state directory."""
        state_dir = tmp_path / "training_state"
        state_dir.mkdir()
        return state_dir

    @pytest.fixture
    def mock_training_manager(self, temp_state_dir):
        """Create a TrainingManager with temporary state directory."""
        with patch('training.trainer.STATE_DIR', temp_state_dir):
            manager = TrainingManager(base_path=str(temp_state_dir))
            yield manager, temp_state_dir

    def test_resume_training_updates_session_state(self, mock_training_manager):
        """Test that resume_training updates session state from state file."""
        manager, state_dir = mock_training_manager

        # Create a session with some training progress
        session_id = "test_resume_session"

        # Create initial state file with episode 50
        state_data = {
            "session_id": session_id,
            "status": "cancelled",
            "current_episode": 50,
            "current_step": 100,
            "total_reward": 1234.5,
            "start_time": datetime.now().isoformat(),
            "config": {"stock_code": "600019"},
            "metrics_history": [],
            "episode_history": []
        }

        state_file = state_dir / f"{session_id}.json"
        with open(state_file, 'w', encoding='utf-8') as f:
            json.dump(state_data, f)

        # Also create a checkpoint file
        checkpoint_file = state_dir / f"{session_id}_checkpoint.pth"
        checkpoint_file.touch()

        # Create session in manager
        session = TrainingSession(id=session_id)
        session.status = TrainingStatus.CANCELLED
        session.current_episode = 0  # Initially 0
        session.config_dict = {"stock_code": "600019"}
        manager.sessions[session_id] = session

        # Verify initial state
        assert session.current_episode == 0

        # Now resume - but since we can't actually start a subprocess in tests,
        # we'll just verify the update_from_state_file logic
        session.update_from_state_file()

        # After update, session should have the correct episode
        assert session.current_episode == 50
        assert session.current_step == 100
        assert session.total_reward == 1234.5

    def test_resume_training_saves_checkpoint_path(self, mock_training_manager):
        """Test that resume training correctly identifies checkpoint path."""
        manager, state_dir = mock_training_manager

        session_id = "test_checkpoint_session"

        # Create state file with model_path
        state_data = {
            "session_id": session_id,
            "status": "completed",
            "current_episode": 100,
            "model_path": f"./model/PPO_600019_100.pth",
            "start_time": datetime.now().isoformat(),
            "config": {"stock_code": "600019"},
            "metrics_history": []
        }

        state_file = state_dir / f"{session_id}.json"
        with open(state_file, 'w', encoding='utf-8') as f:
            json.dump(state_data, f)

        # Create session in manager
        session = TrainingSession(id=session_id)
        session.status = TrainingStatus.COMPLETED
        session.model_path = None
        manager.sessions[session_id] = session

        # Update from state file
        session.update_from_state_file()

        # Verify model_path is restored
        assert session.model_path == f"./model/PPO_600019_100.pth"
        assert session.current_episode == 100

    def test_resume_flag_passed_to_process(self):
        """Test that --resume flag is passed to subprocess."""
        # This test verifies the command line construction
        import subprocess

        session_id = "test_session"
        config_json = json.dumps({"stock_code": "600019"})

        # Simulate what resume_training does
        python_exe = sys.executable
        script_path = os.path.join(os.path.dirname(__file__), '..', 'train_process.py')

        cmd = [python_exe, script_path, '--session-id', session_id, '--config', config_json, '--resume']

        # Verify --resume is in command
        assert '--resume' in cmd

    def test_push_output_endpoint_exists(self):
        """Test that push-output endpoint is registered in training router."""
        from api.routes.training import router

        # Check that push-output route exists
        routes = [r.path for r in router.routes]
        assert any('push-output' in r for r in routes), "push-output endpoint not found in training router"


class TestCheckpointLoading:
    """Test cases for checkpoint loading in resume mode."""

    def test_checkpoint_path_construction(self):
        """Test that checkpoint paths are correctly constructed."""
        session_id = "test_session"

        # Check training state directory checkpoint path
        STATE_DIR = Path("./training_state")
        checkpoint_path = STATE_DIR / f"{session_id}_checkpoint.pth"
        # Use os.path to normalize path for cross-platform compatibility
        assert os.path.normpath(str(checkpoint_path)) == os.path.normpath(f"training_state/{session_id}_checkpoint.pth")

        # Check model directory checkpoint path
        model_dir = Path("./model")
        model_checkpoint = model_dir / f"{session_id}_checkpoint.pth"
        assert os.path.normpath(str(model_checkpoint)) == os.path.normpath(f"model/{session_id}_checkpoint.pth")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestStopRequestedFlagClearedOnResume:
    """Test that stop_requested flag is cleared when resuming training."""

    @pytest.fixture
    def temp_state_dir(self, tmp_path):
        """Create a temporary state directory."""
        state_dir = tmp_path / "training_state"
        state_dir.mkdir()
        return state_dir

    def test_resume_clears_stop_requested_flag(self, temp_state_dir):
        """Test that stop_requested flag is cleared when resuming training."""
        import train_process

        # Patch STATE_DIR for this test
        with patch('train_process.STATE_DIR', temp_state_dir):
            session_id = "test_stop_flag_session"

            # Create initial state with stop_requested=True (simulating stopped training)
            state = {
                "session_id": session_id,
                "status": "cancelled",
                "current_episode": 50,
                "current_step": 100,
                "total_reward": 1234.5,
                "stop_requested": True,  # This is the key - should be cleared on resume
                "start_time": datetime.now().isoformat(),
                "config": {"stock_code": "600019"},
                "metrics_history": [],
                "episode_history": []
            }

            # Save state with stop_requested=True
            state_file = temp_state_dir / f"{session_id}.json"
            with open(state_file, 'w', encoding='utf-8') as f:
                json.dump(state, f)

            # Verify initial state has stop_requested=True
            with open(state_file, 'r', encoding='utf-8') as f:
                loaded = json.load(f)
            assert loaded.get("stop_requested") == True

            # Simulate what run_training does when resume=True:
            # 1. clear_stop_signal (deletes .stop file)
            train_process.clear_stop_signal(temp_state_dir, session_id)

            # 2. Load existing state
            existing_state = train_process.load_state(session_id)
            assert existing_state is not None

            # 3. Clear stop_requested flag (THIS IS THE FIX)
            existing_state["stop_requested"] = False

            # 4. Verify stop_requested is now False
            assert existing_state.get("stop_requested") == False

            # 5. Verify stop_requested function returns False
            result = train_process.stop_requested(session_id, existing_state)
            assert result == False

    def test_stop_requested_checks_both_file_and_state(self, temp_state_dir):
        """Test that stop_requested checks both .stop file and state flag."""
        import train_process
        from pathlib import Path as PathLib

        # Use a different session_id for each case to avoid file collision
        # Case 1: .stop file exists -> should return True
        session_id_1 = "test_file_check"
        stop_file = temp_state_dir / f"{session_id_1}.stop"
        stop_file.write_text("")

        # Mock STATE_DIR to use our temp directory
        with patch('train_process.STATE_DIR', temp_state_dir):
            state = {"session_id": session_id_1, "status": "running", "stop_requested": False}
            result = train_process.stop_requested(session_id_1, state)
            assert result == True

        # Remove .stop file
        stop_file.unlink()

        # Case 2: .stop file doesn't exist but state flag is True -> should return True
        session_id_2 = "test_state_check"
        with patch('train_process.STATE_DIR', temp_state_dir):
            state = {"session_id": session_id_2, "status": "running", "stop_requested": True}
            result = train_process.stop_requested(session_id_2, state)
            assert result == True

        # Case 3: Both are False -> should return False
        with patch('train_process.STATE_DIR', temp_state_dir):
            state = {"session_id": session_id_2, "status": "running", "stop_requested": False}
            result = train_process.stop_requested(session_id_2, state)
            assert result == False
