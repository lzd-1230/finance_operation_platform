"""
Tests for Training Gateway process alive detection.
"""

import pytest
import sys
import os
import time
import json
import subprocess
from pathlib import Path
from unittest.mock import patch, MagicMock
from datetime import datetime

# Add backend to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from training.gateway import is_process_alive, TrainingGateway, TrainingGatewayStatus


class TestProcessAliveDetection:
    """Tests for is_process_alive function."""

    def test_alive_process_returns_true(self):
        """Test that alive process returns True."""
        # Use current process PID
        current_pid = os.getpid()
        assert is_process_alive(current_pid) is True

    def test_dead_process_returns_false(self):
        """Test that non-existent process returns False."""
        # Use a very high PID that likely doesn't exist
        assert is_process_alive(9999999) is False

    def test_invalid_pid_returns_false(self):
        """Test that invalid PID returns False."""
        assert is_process_alive(-1) is False
        assert is_process_alive(0) is False
        assert is_process_alive(None) is False

    def test_subprocess_termination_detection(self):
        """Test that terminated subprocess is detected correctly."""
        # Start a subprocess
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        pid = proc.pid

        # Process should be alive
        assert is_process_alive(pid) is True

        # Terminate the process
        proc.terminate()
        proc.wait(timeout=5)

        # Process should be dead
        assert is_process_alive(pid) is False


class TestGatewayDeadProcessDetection:
    """Tests for Gateway dead process detection."""

    @pytest.fixture
    def temp_state_dir(self, tmp_path):
        """Create a temporary state directory."""
        state_dir = tmp_path / "training_state"
        state_dir.mkdir()
        return state_dir

    @pytest.fixture
    def gateway(self, temp_state_dir):
        """Create a gateway instance with temp state directory."""
        gateway = TrainingGateway()
        gateway._state_dir = temp_state_dir
        return gateway

    def _create_session_state(
        self,
        state_dir: Path,
        session_id: str,
        status: str = "running",
        pid: int = None,
        current_step: int = 100
    ):
        """Create a test session state file."""
        state = {
            "session_id": session_id,
            "status": status,
            "pid": pid or os.getpid(),
            "current_step": current_step,
            "total_steps": 1000,
            "config": {},
            "start_time": datetime.now().isoformat()
        }
        state_file = state_dir / f"{session_id}.json"
        with open(state_file, 'w', encoding='utf-8') as f:
            json.dump(state, f)
        return state

    @pytest.mark.asyncio
    async def test_dead_process_marked_as_failed(self, gateway, temp_state_dir):
        """Test that dead process is marked as failed."""
        # Start a subprocess
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        pid = proc.pid

        # Create session with subprocess PID
        self._create_session_state(temp_state_dir, "test_dead_session", pid=pid)

        # Terminate the process
        proc.terminate()
        proc.wait(timeout=5)

        # Check and mark dead process
        state_file = temp_state_dir / "test_dead_session.json"
        state = json.loads(state_file.read_text(encoding='utf-8'))

        marked = await gateway._check_and_mark_dead_process("test_dead_session", state)
        assert marked is True

        # Verify state was updated
        updated_state = json.loads(state_file.read_text(encoding='utf-8'))
        assert updated_state['status'] == 'failed'
        assert 'terminated unexpectedly' in updated_state.get('error_message', '')

    @pytest.mark.asyncio
    async def test_alive_process_not_marked(self, gateway, temp_state_dir):
        """Test that alive process is not marked as failed."""
        # Create session with current process PID
        self._create_session_state(temp_state_dir, "test_alive_session", pid=os.getpid())

        state_file = temp_state_dir / "test_alive_session.json"
        state = json.loads(state_file.read_text(encoding='utf-8'))

        marked = await gateway._check_and_mark_dead_process("test_alive_session", state)
        assert marked is False

        # Verify state was not changed
        updated_state = json.loads(state_file.read_text(encoding='utf-8'))
        assert updated_state['status'] == 'running'

    @pytest.mark.asyncio
    async def test_completed_session_not_checked(self, gateway, temp_state_dir):
        """Test that completed sessions are not checked."""
        # Create a completed session
        self._create_session_state(temp_state_dir, "test_completed_session", status="completed")

        state_file = temp_state_dir / "test_completed_session.json"
        state = json.loads(state_file.read_text(encoding='utf-8'))

        marked = await gateway._check_and_mark_dead_process("test_completed_session", state)
        assert marked is False

    @pytest.mark.asyncio
    async def test_session_without_pid_not_checked(self, gateway, temp_state_dir):
        """Test that session without PID is not checked."""
        self._create_session_state(temp_state_dir, "test_no_pid_session", pid=None)

        state_file = temp_state_dir / "test_no_pid_session.json"
        state = json.loads(state_file.read_text(encoding='utf-8'))

        marked = await gateway._check_and_mark_dead_process("test_no_pid_session", state)
        assert marked is False


class TestGatewayStopFileDetection:
    """Tests for Gateway .stop file detection."""

    @pytest.fixture
    def temp_state_dir(self, tmp_path):
        """Create a temporary state directory."""
        state_dir = tmp_path / "training_state"
        state_dir.mkdir()
        return state_dir

    @pytest.fixture
    def gateway(self, temp_state_dir):
        """Create a gateway instance with temp state directory."""
        gateway = TrainingGateway()
        gateway._state_dir = temp_state_dir
        return gateway

    def _create_session_state(
        self,
        state_dir: Path,
        session_id: str,
        status: str = "running",
        pid: int = None,
        current_step: int = 100
    ):
        """Create a test session state file."""
        state = {
            "session_id": session_id,
            "status": status,
            "pid": pid or os.getpid(),
            "current_step": current_step,
            "total_steps": 1000,
            "config": {},
            "start_time": datetime.now().isoformat()
        }
        state_file = state_dir / f"{session_id}.json"
        with open(state_file, 'w', encoding='utf-8') as f:
            json.dump(state, f)
        return state

    def _create_stop_file(self, state_dir: Path, session_id: str):
        """Create a .stop file for a session."""
        stop_file = state_dir / f"{session_id}.stop"
        stop_file.touch()
        return stop_file

    @pytest.mark.asyncio
    async def test_stop_file_marks_session_cancelled(self, gateway, temp_state_dir):
        """Test that .stop file marks session as cancelled."""
        # Create session with .stop file
        self._create_session_state(temp_state_dir, "test_stop_session")
        self._create_stop_file(temp_state_dir, "test_stop_session")

        state_file = temp_state_dir / "test_stop_session.json"
        state = json.loads(state_file.read_text(encoding='utf-8'))

        marked = await gateway._check_stop_file("test_stop_session", state)
        assert marked is True

        # Verify state was updated
        updated_state = json.loads(state_file.read_text(encoding='utf-8'))
        assert updated_state['status'] == 'cancelled'

    @pytest.mark.asyncio
    async def test_no_stop_file_not_marked(self, gateway, temp_state_dir):
        """Test that session without .stop file is not marked."""
        # Create session without .stop file
        self._create_session_state(temp_state_dir, "test_no_stop_session")

        state_file = temp_state_dir / "test_no_stop_session.json"
        state = json.loads(state_file.read_text(encoding='utf-8'))

        marked = await gateway._check_stop_file("test_no_stop_session", state)
        assert marked is False

        # Verify state was not changed
        updated_state = json.loads(state_file.read_text(encoding='utf-8'))
        assert updated_state['status'] == 'running'

    @pytest.mark.asyncio
    async def test_completed_session_stop_file_not_checked(self, gateway, temp_state_dir):
        """Test that completed sessions with .stop file are not checked."""
        # Create completed session with .stop file
        self._create_session_state(temp_state_dir, "test_completed_stop", status="completed")
        self._create_stop_file(temp_state_dir, "test_completed_stop")

        state_file = temp_state_dir / "test_completed_stop.json"
        state = json.loads(state_file.read_text(encoding='utf-8'))

        marked = await gateway._check_stop_file("test_completed_stop", state)
        assert marked is False

        # Verify state was not changed
        updated_state = json.loads(state_file.read_text(encoding='utf-8'))
        assert updated_state['status'] == 'completed'


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
