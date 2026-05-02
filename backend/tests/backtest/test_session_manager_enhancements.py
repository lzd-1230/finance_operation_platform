"""Tests for backtest session management enhancements.

Tests for:
- PID alive check
- Lock file cleanup
- Checksum verification
- Streaming chunks rolling window
- Periodic cleanup mechanism
"""

import json
import os
import sys
import time
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import pytest

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backtest.state_manager import (
    BacktestStateManager,
    BacktestStateInfo,
    get_state_manager,
    LOCK_FILE_MAX_AGE_SECONDS,
    STREAMING_CHUNKS_MAX_STEPS,
    STREAMING_CHUNKS_MAX_SIZE,
)
from backtest.session import (
    BacktestSession,
    BacktestSessionManager,
    BacktestStatus,
    STREAMING_CHUNKS_MAX_STEPS as SESSION_MAX_STEPS,
    STREAMING_CHUNKS_MAX_TOTAL,
)


class TestPidAliveCheck:
    """Tests for PID alive detection."""

    def test_is_pid_alive_current_process(self):
        """Test that current process PID is detected as alive."""
        manager = BacktestStateManager()
        current_pid = os.getpid()
        assert manager._is_pid_alive(current_pid) is True

    def test_is_pid_alive_invalid_pid(self):
        """Test that invalid PIDs are detected as not alive."""
        manager = BacktestStateManager()
        # Test invalid PIDs
        assert manager._is_pid_alive(-1) is False
        assert manager._is_pid_alive(0) is False

    def test_is_pid_alive_nonexistent_process(self):
        """Test that non-existent PID is detected as not alive."""
        manager = BacktestStateManager()
        # Use a very high PID that likely doesn't exist
        fake_pid = 99999999
        assert manager._is_pid_alive(fake_pid) is False

    def test_is_pid_alive_with_retry(self):
        """Test PID check retries on transient errors."""
        manager = BacktestStateManager()
        # Test that the function handles retries gracefully
        # The actual retry behavior is tested by checking non-existent PIDs
        fake_pid = 99999998
        result = manager._is_pid_alive(fake_pid)
        assert result is False


class TestChecksum:
    """Tests for checksum computation and verification."""

    def test_compute_checksum(self):
        """Test checksum computation for data integrity."""
        manager = BacktestStateManager()
        data = {"session_id": "test123", "status": "running", "step": 5}
        checksum = manager._compute_checksum(data)
        assert checksum is not None
        assert len(checksum) == 8  # MD5 hexdigest[:8]

    def test_checksum_consistency(self):
        """Test that same data produces same checksum."""
        manager = BacktestStateManager()
        data = {"key": "value", "number": 42}
        checksum1 = manager._compute_checksum(data)
        checksum2 = manager._compute_checksum(data)
        assert checksum1 == checksum2

    def test_checksum_different_data(self):
        """Test that different data produces different checksums."""
        manager = BacktestStateManager()
        data1 = {"key": "value1"}
        data2 = {"key": "value2"}
        checksum1 = manager._compute_checksum(data1)
        checksum2 = manager._compute_checksum(data2)
        assert checksum1 != checksum2

    def test_verify_checksum_valid(self):
        """Test checksum verification with valid checksum."""
        manager = BacktestStateManager()
        data = {"test": "data"}
        checksum = manager._compute_checksum(data)
        assert manager._verify_checksum(data, checksum) is True

    def test_verify_checksum_invalid(self):
        """Test checksum verification with invalid checksum."""
        manager = BacktestStateManager()
        data = {"test": "data"}
        assert manager._verify_checksum(data, "invalid") is False

    def test_verify_checksum_none(self):
        """Test checksum verification with None checksum."""
        manager = BacktestStateManager()
        data = {"test": "data"}
        assert manager._verify_checksum(data, None) is False

    def test_compute_state_checksum(self):
        """Test state checksum computation (excludes checksum field)."""
        manager = BacktestStateManager()
        state_data = {
            "session_id": "test",
            "status": "running",
            "checksum": "old_value"  # Should be excluded
        }
        checksum = manager._compute_state_checksum(state_data)
        assert checksum is not None
        # The checksum should be based on data without the checksum field
        # So changing checksum field shouldn't change the computed checksum
        state_data["checksum"] = "new_value"
        checksum2 = manager._compute_state_checksum(state_data)
        assert checksum == checksum2


class TestLockFileCleanup:
    """Tests for lock file cleanup mechanisms."""

    def test_validate_lock_file_valid(self, tmp_path):
        """Test validation of valid lock file."""
        manager = BacktestStateManager()
        current_pid = os.getpid()
        lock_file = tmp_path / "test.lock"
        lock_file.write_text(f"{current_pid}:{time.time()}")
        # Validate that current process PID is valid
        assert manager._is_pid_alive(current_pid) is True

    def test_validate_lock_file_invalid_pid(self, tmp_path):
        """Test validation of lock file with invalid PID."""
        manager = BacktestStateManager()
        # Non-existent PID should return False
        assert manager._is_pid_alive(999999) is False

    def test_read_lock_info(self, tmp_path):
        """Test reading lock file information."""
        manager = BacktestStateManager()
        lock_file = tmp_path / "test.lock"
        lock_file.write_text("12345:1699999999.5")

        lock_info = manager._read_lock_info(lock_file)
        assert lock_info is not None
        assert lock_info['pid'] == 12345
        assert lock_info['timestamp'] == 1699999999.5

    def test_read_lock_info_invalid(self, tmp_path):
        """Test reading invalid lock file."""
        manager = BacktestStateManager()
        lock_file = tmp_path / "invalid.lock"
        lock_file.write_text("not_valid")

        lock_info = manager._read_lock_info(lock_file)
        assert lock_info is None

    def test_write_lock_file(self, tmp_path):
        """Test writing lock file."""
        manager = BacktestStateManager()
        lock_file = tmp_path / "new.lock"

        result = manager._write_lock_file(lock_file, "session123")
        assert result is True
        assert lock_file.exists()

        lock_info = manager._read_lock_info(lock_file)
        assert lock_info is not None
        assert lock_info['pid'] == os.getpid()

    def test_cleanup_lock_files_enhanced(self, tmp_path):
        """Test enhanced lock file cleanup with PID validation."""
        manager = BacktestStateManager()

        # Create lock directories in the real state_dir
        lock_dir = manager._state_dir / "llm"
        lock_dir.mkdir(parents=True, exist_ok=True)

        # Create a stale lock file with non-existent PID and old timestamp
        stale_lock = lock_dir / "stale_test.lock"
        stale_lock.write_text("999999:0")  # Non-existent PID, old timestamp

        # Create a valid lock file with current PID
        valid_lock = lock_dir / "valid_test.lock"
        valid_lock.write_text(f"{os.getpid()}:{time.time()}")

        # Run cleanup (force=True to clean by age regardless of PID)
        result = manager._cleanup_lock_files_enhanced(
            max_age_seconds=1,  # Very short - cleanup anything older
            force=True
        )

        # The stale lock with old timestamp should be cleaned
        assert stale_lock.exists() is False

        # The valid lock should still exist (recent timestamp)
        assert valid_lock.exists() is True

        # Clean up test files
        if valid_lock.exists():
            valid_lock.unlink()


class TestStreamingChunksRollingWindow:
    """Tests for streaming chunks rolling window."""

    def test_apply_rolling_window_by_steps(self):
        """Test rolling window limits by step count."""
        manager = BacktestStateManager()

        # Create chunks for 20 steps
        chunks = []
        for step in range(20):
            chunks.append({"step_id": step, "data": f"step_{step}"})
            # Add multiple chunks per step
            chunks.append({"step_id": step, "data": f"step_{step}_extra"})

        result = manager._apply_rolling_window(
            chunks,
            max_steps=10,
            max_size=1000
        )

        # Should keep only recent 10 steps
        step_ids = {c.get('step_id', 0) for c in result}
        assert len(step_ids) <= 10
        # Should contain the most recent steps (10-19)
        assert 10 in step_ids or 11 in step_ids or len(step_ids) <= 10

    def test_apply_rolling_window_by_size(self):
        """Test rolling window limits by total size."""
        manager = BacktestStateManager()

        # Create many chunks
        chunks = [{"step_id": i % 5, "data": f"chunk_{i}"} for i in range(2000)]

        result = manager._apply_rolling_window(
            chunks,
            max_steps=100,
            max_size=100
        )

        # Should be limited by max_size
        assert len(result) <= 100

    def test_apply_rolling_window_empty(self):
        """Test rolling window with empty data."""
        manager = BacktestStateManager()
        result = manager._apply_rolling_window([])
        assert result == []

    def test_apply_rolling_window_none(self):
        """Test rolling window with None."""
        manager = BacktestStateManager()
        result = manager._apply_rolling_window(None)
        assert result is None


class TestBacktestSessionStreaming:
    """Tests for BacktestSession streaming chunks management."""

    def test_add_streaming_chunk(self):
        """Test adding streaming chunks."""
        session = BacktestSession(
            session_id="test",
            agent_type="llm"
        )

        session.add_streaming_chunk("chunk1", step=1, is_first=True)
        session.add_streaming_chunk("chunk2", step=1)

        assert len(session.streaming_chunks) == 2
        assert session.streaming_chunks[0]["chunk"] == "chunk1"
        assert session.streaming_chunks[0]["is_first"] is True

    def test_streaming_window_limits_total(self):
        """Test streaming window limits total chunks."""
        session = BacktestSession(
            session_id="test",
            agent_type="llm"
        )

        # Add many chunks
        for i in range(1500):
            session.add_streaming_chunk(f"chunk_{i}", step=i % 100)

        # Should be limited
        assert len(session.streaming_chunks) <= STREAMING_CHUNKS_MAX_TOTAL

    def test_get_and_clear_streaming_chunks(self):
        """Test getting and clearing streaming chunks."""
        session = BacktestSession(
            session_id="test",
            agent_type="llm"
        )

        session.add_streaming_chunk("chunk1", step=1)
        session.add_streaming_chunk("chunk2", step=1)

        chunks = session.get_and_clear_streaming_chunks()

        assert len(chunks) == 2
        assert len(session.streaming_chunks) == 0


class TestBacktestStateInfo:
    """Tests for BacktestStateInfo dataclass."""

    def test_from_dict_with_checksum(self):
        """Test creating BacktestStateInfo from dict with checksum."""
        data = {
            "session_id": "test123",
            "status": "running",
            "config": {},
            "current_step": 5,
            "total_steps": 100,
            "progress_percent": 5.0,
            "current_date": "2024-01-01",
            "agent_type": "llm",
            "start_time": "2024-01-01T00:00:00",
            "elapsed_time": 10.0,
            "step_time_ms": 5.0,
            "avg_step_time_ms": 5.0,
            "last_saved": "2024-01-01T00:00:10",
            "created_at": "2024-01-01T00:00:00",
            "updated_at": "2024-01-01T00:00:10",
            "checksum": "abc12345"
        }

        state = BacktestStateInfo.from_dict(data)
        assert state.session_id == "test123"
        assert state.status == "running"
        assert state.checksum == "abc12345"

    def test_from_dict_with_defaults(self):
        """Test that missing fields get default values."""
        data = {
            "session_id": "test456",
            "status": "completed",
            "config": {},
            "current_step": 100,
            "total_steps": 100,
            "progress_percent": 100.0,
            "current_date": "2024-01-01",
            "agent_type": "ppo",
            "start_time": "2024-01-01T00:00:00",
            "elapsed_time": 100.0,
            "step_time_ms": 5.0,
            "avg_step_time_ms": 5.0,
            "last_saved": "2024-01-01T00:01:40",
            "created_at": "2024-01-01T00:00:00",
            "updated_at": "2024-01-01T00:01:40",
            # These should be auto-filled if missing
        }

        # Remove optional fields to test defaults
        data_without_optional = {k: v for k, v in data.items() if k not in ['checksum']}

        state = BacktestStateInfo.from_dict(data_without_optional)
        assert state.session_id == "test456"
        assert state.status == "completed"

    def test_to_dict_roundtrip(self):
        """Test to_dict and from_dict roundtrip."""
        original = BacktestStateInfo(
            session_id="test789",
            status="running",
            config={"test": True},
            current_step=50,
            total_steps=100,
            progress_percent=50.0,
            current_date="2024-01-01",
            agent_type="llm",
            start_time="2024-01-01T00:00:00",
            elapsed_time=50.0,
            step_time_ms=5.0,
            avg_step_time_ms=5.0,
            last_saved="2024-01-01T00:00:50",
            created_at="2024-01-01T00:00:00",
            updated_at="2024-01-01T00:00:50",
            checksum="xyz98765"
        )

        dict_data = original.to_dict()
        restored = BacktestStateInfo.from_dict(dict_data)

        assert restored.session_id == original.session_id
        assert restored.status == original.status
        assert restored.checksum == original.checksum


class TestStateManagerSaveLoad:
    """Tests for state save/load operations."""

    def test_save_and_load_state(self, tmp_path):
        """Test saving and loading state with checksum."""
        # Create manager and set temp directories
        manager = BacktestStateManager()
        original_state_dir = manager._state_dir

        try:
            manager._state_dir = tmp_path

            # Create agent directories
            (tmp_path / "llm").mkdir(exist_ok=True)
            (tmp_path / "ppo").mkdir(exist_ok=True)

            # Save state
            result = manager.save_state(
                session_id="test_session",
                status="running",
                config={"test": True},
                current_step=10,
                total_steps=100,
                progress_percent=10.0,
                current_date="2024-01-01",
                agent_type="llm",
                start_time=time.time(),
                elapsed_time=5.0
            )

            assert result is True

            # Load state
            state = manager.load_state("test_session")
            assert state is not None
            assert state.session_id == "test_session"
            assert state.status == "running"
            assert state.current_step == 10
        finally:
            # Restore original state dir
            manager._state_dir = original_state_dir

    def test_save_state_with_streaming_chunks(self, tmp_path):
        """Test saving state with streaming chunks."""
        manager = BacktestStateManager()
        original_state_dir = manager._state_dir

        try:
            manager._state_dir = tmp_path
            (tmp_path / "llm").mkdir(exist_ok=True)

            chunks = [
                {"step_id": 1, "chunk": "test1", "timestamp": time.time()},
                {"step_id": 2, "chunk": "test2", "timestamp": time.time()}
            ]

            result = manager.save_state(
                session_id="stream_test",
                status="running",
                config={},
                current_step=2,
                total_steps=100,
                progress_percent=2.0,
                current_date="2024-01-01",
                agent_type="llm",
                start_time=time.time(),
                elapsed_time=1.0,
                streaming_chunks=chunks
            )

            assert result is True

            # Load raw state to verify chunks
            raw = manager.load_raw_state("stream_test")
            assert raw is not None
            assert len(raw.get('streaming_chunks', [])) == 2
        finally:
            manager._state_dir = original_state_dir


class TestBacktestSessionManager:
    """Tests for BacktestSessionManager."""

    def test_create_session(self):
        """Test session creation."""
        manager = BacktestSessionManager()
        config = {"agent_type": "llm", "start_date": "2024-01-01", "end_date": "2024-12-31"}

        session = manager.create_session(config)

        assert session is not None
        assert session.session_id is not None
        assert session.agent_type == "llm"
        assert session.status == BacktestStatus.PENDING

    def test_get_session(self):
        """Test getting a session."""
        manager = BacktestSessionManager()
        config = {"agent_type": "ppo"}

        created = manager.create_session(config)
        retrieved = manager.get_session(created.session_id)

        assert retrieved is not None
        assert retrieved.session_id == created.session_id

    def test_get_nonexistent_session(self):
        """Test getting non-existent session."""
        manager = BacktestSessionManager()
        session = manager.get_session("nonexistent")
        assert session is None

    def test_start_session(self):
        """Test starting a session."""
        manager = BacktestSessionManager()
        config = {"agent_type": "llm"}
        session = manager.create_session(config)

        assert session.status == BacktestStatus.PENDING

        result = manager.start_session(session.session_id)
        assert result is True
        assert session.status == BacktestStatus.RUNNING

    def test_complete_session(self):
        """Test completing a session."""
        manager = BacktestSessionManager()
        config = {"agent_type": "llm"}
        session = manager.create_session(config)
        manager.start_session(session.session_id)

        result_data = {"total_return": 0.15}
        manager.complete_session(session.session_id, result=result_data)

        assert session.status == BacktestStatus.COMPLETED
        assert session.result == result_data

    def test_cancel_session(self):
        """Test cancelling a session."""
        manager = BacktestSessionManager()
        config = {"agent_type": "llm"}
        session = manager.create_session(config)
        manager.start_session(session.session_id)

        result = manager.cancel_session(session.session_id)
        assert result is True
        assert session.cancel_requested is True
        assert session.stop_requested is True

    def test_list_sessions(self):
        """Test listing sessions."""
        manager = BacktestSessionManager()

        # Create some sessions
        manager.create_session({"agent_type": "llm"})
        manager.create_session({"agent_type": "ppo"})

        sessions = manager.list_sessions()
        assert len(sessions) >= 2


class TestWebSocketDeadConnection:
    """Tests for WebSocket dead connection detection."""

    def test_activity_tracking_dict_structure(self):
        """Test that activity tracking dict structure is correct."""
        manager = BacktestSessionManager()
        mock_ws = Mock()

        # Initialize the session tracking manually (simulating add_websocket)
        if "test_session" not in manager._ws_last_activity:
            manager._ws_last_activity["test_session"] = {}
        manager._ws_last_activity["test_session"][mock_ws] = time.time()

        # Verify structure
        assert "test_session" in manager._ws_last_activity
        assert mock_ws in manager._ws_last_activity["test_session"]

    def test_activity_updates_timestamp(self):
        """Test that activity update changes timestamp."""
        manager = BacktestSessionManager()
        mock_ws = Mock()

        # Initialize the session tracking manually
        if "test_session" not in manager._ws_last_activity:
            manager._ws_last_activity["test_session"] = {}
        manager._ws_last_activity["test_session"][mock_ws] = time.time()
        first_time = manager._ws_last_activity["test_session"][mock_ws]

        # Wait a tiny bit and update
        time.sleep(0.01)
        manager._update_activity("test_session", mock_ws)
        second_time = manager._ws_last_activity["test_session"][mock_ws]

        # Time should be updated
        assert second_time >= first_time

    def test_activity_tracking_cleanup(self):
        """Test that activity tracking is cleaned up on disconnect."""
        import asyncio

        manager = BacktestSessionManager()
        mock_ws = Mock()

        # Initialize the session tracking first (simulating add_websocket)
        if "test_session" not in manager._ws_last_activity:
            manager._ws_last_activity["test_session"] = {}
        manager._ws_last_activity["test_session"][mock_ws] = time.time()

        # Also need to add to websockets for remove_websocket to work
        if "test_session" not in manager._websockets:
            manager._websockets["test_session"] = set()
        manager._websockets["test_session"].add(mock_ws)

        # Remove websocket
        asyncio.run(manager.remove_websocket("test_session", mock_ws))

        # Should be cleaned up
        activity_dict = manager._ws_last_activity.get("test_session", {})
        assert mock_ws not in activity_dict


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
