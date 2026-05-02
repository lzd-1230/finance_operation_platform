"""
Unit tests for Prompt Tuning Session Heartbeat and Zombie Detection.

Tests for:
- Heartbeat update functionality
- Zombie session detection
- Session state recovery
- Concurrent access safety
- API integration
"""

import pytest
import asyncio
import time
import sys
import os
from unittest.mock import patch, MagicMock, AsyncMock
from datetime import datetime

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)


@pytest.fixture(autouse=True)
def reset_singleton():
    """Reset the session manager singleton before each test."""
    import backend.prompt_tuning.session_manager as smodule

    smodule._session_manager = None
    yield
    smodule._session_manager = None


@pytest.fixture
def manager():
    """Create a fresh TuningSessionManager for each test."""
    from backend.prompt_tuning.session_manager import TuningSessionManager

    return TuningSessionManager()


class TestHeartbeatUpdate:
    """Tests for heartbeat update functionality."""

    def test_update_heartbeat_basic(self, manager):
        """Test that update_heartbeat correctly records timestamp."""
        before = time.time()

        manager.update_heartbeat("test-session")

        after = time.time()
        heartbeat = manager.get_heartbeat("test-session")

        assert heartbeat is not None
        assert before <= heartbeat <= after

    def test_update_heartbeat_multiple_sessions(self, manager):
        """Test heartbeat updates for multiple sessions."""
        # Update heartbeats for different sessions
        manager.update_heartbeat("session-1")
        time.sleep(0.01)  # Small delay to ensure different timestamps
        manager.update_heartbeat("session-2")

        # Both should have valid heartbeats
        assert manager.get_heartbeat("session-1") is not None
        assert manager.get_heartbeat("session-2") is not None

        # session-1 should have earlier or equal heartbeat
        assert manager.get_heartbeat("session-1") <= manager.get_heartbeat("session-2")

    def test_update_heartbeat_overwrite(self, manager):
        """Test that heartbeat is updated (not duplicated) on subsequent calls."""
        manager.update_heartbeat("test-session")
        first_heartbeat = manager.get_heartbeat("test-session")

        time.sleep(0.01)
        manager.update_heartbeat("test-session")
        second_heartbeat = manager.get_heartbeat("test-session")

        assert second_heartbeat > first_heartbeat

    def test_get_heartbeat_nonexistent(self, manager):
        """Test get_heartbeat returns None for non-existent session."""
        assert manager.get_heartbeat("nonexistent") is None

    def test_get_heartbeat_after_remove_session(self, manager):
        """Test heartbeat is cleared when session is removed."""
        manager.update_heartbeat("test-session")
        assert manager.get_heartbeat("test-session") is not None

        manager.remove_session("test-session")
        assert manager.get_heartbeat("test-session") is None


class TestZombieDetection:
    """Tests for zombie session detection."""

    def test_check_zombie_sessions_empty(self, manager):
        """Test zombie detection with no sessions."""
        with patch(
            "backend.prompt_tuning.session_manager.get_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = []
            mock_sm.return_value = mock_state_mgr

            zombies = manager.check_zombie_sessions(timeout_seconds=300)
            assert zombies == []

    def test_check_zombie_sessions_running_task(self, manager):
        """Test that sessions with running tasks are not marked as zombies."""
        from backend.prompt_tuning.models import TuningSession

        # Create a running session
        session = TuningSession(session_id="active-session", status="running")
        manager.set_session(session)
        manager.update_heartbeat("active-session")

        # Create a mock running task
        mock_task = MagicMock()
        mock_task.done.return_value = False
        manager._running_tasks["active-session"] = mock_task

        with patch(
            "backend.prompt_tuning.session_manager.get_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = []
            mock_sm.return_value = mock_state_mgr

            zombies = manager.check_zombie_sessions(timeout_seconds=300)
            assert "active-session" not in zombies

    def test_check_zombie_sessions_completed_task(self, manager):
        """Test that sessions with completed tasks are marked as zombies."""
        from backend.prompt_tuning.models import TuningSession

        # Create a running session
        session = TuningSession(session_id="zombie-session", status="running")
        manager.set_session(session)
        manager.update_heartbeat("zombie-session")

        # Create a mock completed task
        mock_task = MagicMock()
        mock_task.done.return_value = True
        manager._running_tasks["zombie-session"] = mock_task

        with patch(
            "backend.prompt_tuning.session_manager.get_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = []
            mock_sm.return_value = mock_state_mgr

            zombies = manager.check_zombie_sessions(timeout_seconds=300)
            assert "zombie-session" in zombies

    def test_check_zombie_sessions_heartbeat_timeout(self, manager):
        """Test that sessions with stale heartbeats are marked as zombies."""
        from backend.prompt_tuning.models import TuningSession

        # Create a running session with old heartbeat
        session = TuningSession(session_id="timeout-session", status="running")
        manager.set_session(session)

        # Set heartbeat to 10 minutes ago
        manager._last_heartbeat["timeout-session"] = time.time() - 600

        with patch(
            "backend.prompt_tuning.session_manager.get_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = []
            mock_sm.return_value = mock_state_mgr

            zombies = manager.check_zombie_sessions(
                timeout_seconds=300
            )  # 5 min timeout
            assert "timeout-session" in zombies

    def test_check_zombie_sessions_no_heartbeat(self, manager):
        """Test that sessions without heartbeat are marked as zombies."""
        from backend.prompt_tuning.models import TuningSession

        # Create a running session without heartbeat
        session = TuningSession(session_id="no-heartbeat-session", status="running")
        manager.set_session(session)
        # Don't update heartbeat

        with patch(
            "backend.prompt_tuning.session_manager.get_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = []
            mock_sm.return_value = mock_state_mgr

            zombies = manager.check_zombie_sessions(timeout_seconds=300)
            assert "no-heartbeat-session" in zombies

    def test_check_zombie_sessions_non_running(self, manager):
        """Test that non-running sessions are not marked as zombies."""
        from backend.prompt_tuning.models import TuningSession

        # Create a completed session
        session = TuningSession(session_id="completed-session", status="completed")
        manager.set_session(session)

        with patch(
            "backend.prompt_tuning.session_manager.get_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = []
            mock_sm.return_value = mock_state_mgr

            zombies = manager.check_zombie_sessions(timeout_seconds=300)
            assert "completed-session" not in zombies

    def test_check_zombie_sessions_mixed(self, manager):
        """Test zombie detection with mixed session states."""
        from backend.prompt_tuning.models import TuningSession

        # Active session (should not be zombie)
        active = TuningSession(session_id="active", status="running")
        manager.set_session(active)
        manager.update_heartbeat("active")
        mock_active_task = MagicMock()
        mock_active_task.done.return_value = False
        manager._running_tasks["active"] = mock_active_task

        # Zombie session (task done)
        zombie_session = TuningSession(session_id="zombie-task", status="running")
        manager.set_session(zombie_session)
        manager.update_heartbeat("zombie-task")
        mock_zombie_task = MagicMock()
        mock_zombie_task.done.return_value = True
        manager._running_tasks["zombie-task"] = mock_zombie_task

        # Completed session (should not be zombie)
        completed = TuningSession(session_id="completed", status="completed")
        manager.set_session(completed)

        with patch(
            "backend.prompt_tuning.session_manager.get_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = []
            mock_sm.return_value = mock_state_mgr

            zombies = manager.check_zombie_sessions(timeout_seconds=300)

            assert "active" not in zombies
            assert "zombie-task" in zombies
            assert "completed" not in zombies

    def test_check_zombie_sessions_custom_timeout(self, manager):
        """Test zombie detection with custom timeout value."""
        from backend.prompt_tuning.models import TuningSession

        # Create session with heartbeat 2 seconds ago
        session = TuningSession(session_id="session", status="running")
        manager.set_session(session)
        manager._last_heartbeat["session"] = time.time() - 2

        # Register a mock task that is still alive so is_task_alive returns True
        mock_task = MagicMock()
        mock_task.done.return_value = False
        manager._running_tasks["session"] = mock_task

        with patch(
            "backend.prompt_tuning.session_manager.get_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = []
            mock_sm.return_value = mock_state_mgr

            # With 5 second timeout, should NOT be zombie
            zombies = manager.check_zombie_sessions(timeout_seconds=5)
            assert "session" not in zombies

            # With 1 second timeout, SHOULD be zombie
            zombies = manager.check_zombie_sessions(timeout_seconds=1)
            assert "session" in zombies


class TestStateRecovery:
    """Tests for session state recovery."""

    def test_has_running_session_from_memory(self, manager):
        """Test has_running_session detects running sessions in memory."""
        with patch(
            "backend.prompt_tuning.session_manager.get_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = []
            mock_sm.return_value = mock_state_mgr

            assert manager.has_running_session() is False

            from backend.prompt_tuning.models import TuningSession

            session = TuningSession(session_id="running", status="running")
            manager.set_session(session)

            # With no task registered, this is a zombie session
            assert manager.has_running_session() is False

    def test_has_running_session_with_done_task(self, manager):
        """Test has_running_session for memory session with done task (zombie)."""
        with patch(
            "backend.prompt_tuning.session_manager.get_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = []
            mock_sm.return_value = mock_state_mgr

            from backend.prompt_tuning.models import TuningSession

            session = TuningSession(session_id="running", status="running")
            manager.set_session(session)

            # Add a done task (zombie session)
            mock_task = MagicMock()
            mock_task.done.return_value = True
            manager._running_tasks["running"] = mock_task

            # Zombie session should return False
            assert manager.has_running_session() is False

    def test_has_running_session_empty_tasks(self, manager):
        """Test has_running_session handles missing task (zombie)."""
        with patch(
            "backend.prompt_tuning.session_manager.get_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = []
            mock_sm.return_value = mock_state_mgr

            from backend.prompt_tuning.models import TuningSession

            session = TuningSession(session_id="running", status="running")
            manager.set_session(session)
            # No task registered (zombie session)

            # Zombie session should return False
            assert manager.has_running_session() is False

    def test_has_running_session_pending(self, manager):
        """Test has_running_session returns False for pending session."""
        with patch(
            "backend.prompt_tuning.session_manager.get_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = []
            mock_sm.return_value = mock_state_mgr

            from backend.prompt_tuning.models import TuningSession

            session = TuningSession(session_id="pending", status="pending")
            manager.set_session(session)

            # Pending status should return False
            assert manager.has_running_session() is False

    def test_get_running_session_id(self, manager):
        """Test get_running_session_id returns correct ID."""
        with patch(
            "backend.prompt_tuning.session_manager.get_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = []
            mock_sm.return_value = mock_state_mgr

            # Empty
            assert manager.get_running_session_id() is None

            from backend.prompt_tuning.models import TuningSession

            # Add running session with alive task
            session = TuningSession(session_id="running-1", status="running")
            manager.set_session(session)
            mock_task = MagicMock()
            mock_task.done.return_value = False
            manager._running_tasks["running-1"] = mock_task

            assert manager.get_running_session_id() == "running-1"


class TestConcurrentSafety:
    """Tests for concurrent access safety."""

    @pytest.mark.asyncio
    async def test_concurrent_websocket_add(self):
        """Test concurrent WebSocket additions don't cause errors - same object can be added multiple times."""
        from backend.prompt_tuning.session_manager import TuningSessionManager

        mgr = TuningSessionManager()
        # Use the same mock object - in real usage this shouldn't happen,
        # but the lock ensures no errors occur during concurrent access
        mock_ws = AsyncMock()

        # Add same WebSocket from multiple coroutines - should not raise errors
        await asyncio.gather(
            mgr.add_websocket("session", mock_ws),
            mgr.add_websocket("session", mock_ws),
            mgr.add_websocket("session", mock_ws),
        )

        # Verify no errors occurred - actual behavior allows duplicates
        # (The lock ensures thread-safety but doesn't prevent duplicates of same object)
        assert len(mgr._websockets.get("session", [])) >= 1

    @pytest.mark.asyncio
    async def test_concurrent_websocket_add_unique(self):
        """Test concurrent WebSocket additions with unique objects."""
        from backend.prompt_tuning.session_manager import TuningSessionManager

        mgr = TuningSessionManager()
        # Use different mock objects
        mock_ws1 = AsyncMock()
        mock_ws2 = AsyncMock()
        mock_ws3 = AsyncMock()

        # Add different WebSockets concurrently
        await asyncio.gather(
            mgr.add_websocket("session", mock_ws1),
            mgr.add_websocket("session", mock_ws2),
            mgr.add_websocket("session", mock_ws3),
        )

        # All 3 unique WebSockets should be added
        assert len(mgr._websockets.get("session", [])) == 3

    @pytest.mark.asyncio
    async def test_concurrent_websocket_broadcast(self):
        """Test concurrent broadcasts don't interfere."""
        from backend.prompt_tuning.session_manager import TuningSessionManager

        mgr = TuningSessionManager()
        mgr._websockets["session"] = []
        mock_ws = AsyncMock()
        mock_ws.send_json = AsyncMock()
        mgr._websockets["session"].append(mock_ws)

        # Concurrent broadcasts
        tasks = [
            mgr.broadcast("session", {"type": "test", "data": i}) for i in range(5)
        ]
        await asyncio.gather(*tasks)

        # All 5 messages should be sent
        assert mock_ws.send_json.call_count == 5

    def test_concurrent_session_update(self):
        """Test concurrent session updates are handled."""
        from backend.prompt_tuning.session_manager import TuningSessionManager
        from backend.prompt_tuning.models import TuningSession

        mgr = TuningSessionManager()

        async def update_session(session_id: str):
            for _ in range(10):
                session = TuningSession(session_id=session_id, status="running")
                mgr.set_session(session)
                mgr.update_heartbeat(session_id)
                await asyncio.sleep(0.001)

        async def check_session(session_id: str):
            for _ in range(10):
                _ = mgr.get_session(session_id)
                _ = mgr.get_heartbeat(session_id)
                await asyncio.sleep(0.001)

        async def run_concurrent():
            await asyncio.gather(
                update_session("concurrent-session"),
                check_session("concurrent-session"),
            )

        asyncio.run(run_concurrent())

        # Session should still be accessible
        assert mgr.get_session("concurrent-session") is not None


class TestTaskManagement:
    """Tests for task registration and lifecycle."""

    def test_register_task_sets_heartbeat(self, manager):
        """Test that register_task also sets initial heartbeat."""
        mock_task = MagicMock()
        manager.register_task("test-session", mock_task)

        assert manager._last_heartbeat.get("test-session") is not None
        assert manager._running_tasks.get("test-session") == mock_task

    def test_is_task_alive_with_task(self, manager):
        """Test is_task_alive correctly identifies alive tasks."""
        # No task
        assert manager.is_task_alive("nonexistent") is False

        # Alive task
        mock_alive = MagicMock()
        mock_alive.done.return_value = False
        manager._running_tasks["alive"] = mock_alive
        assert manager.is_task_alive("alive") is True

        # Done task
        mock_done = MagicMock()
        mock_done.done.return_value = True
        manager._running_tasks["done"] = mock_done
        assert manager.is_task_alive("done") is False


class TestSessionLifecycle:
    """Tests for complete session lifecycle."""

    def test_session_lifecycle(self, manager):
        """Test complete session lifecycle from creation to removal."""
        from backend.prompt_tuning.models import TuningSession

        # Create
        session = TuningSession(
            session_id="lifecycle-test", status="running", config={"max_rounds": 5}
        )
        manager.set_session(session)
        manager.update_heartbeat("lifecycle-test")

        # Verify created
        assert manager.get_session("lifecycle-test") is not None
        assert manager.get_heartbeat("lifecycle-test") is not None

        # Simulate task registration with alive task
        mock_task = MagicMock()
        mock_task.done.return_value = False
        manager.register_task("lifecycle-test", mock_task)

        # Check task alive
        assert manager.is_task_alive("lifecycle-test") is True

        # Task completes
        mock_task.done.return_value = True

        # Should be detected as zombie
        with patch(
            "backend.prompt_tuning.session_manager.get_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = []
            mock_sm.return_value = mock_state_mgr

            zombies = manager.check_zombie_sessions(timeout_seconds=300)
            assert "lifecycle-test" in zombies

        # Remove session
        manager.remove_session("lifecycle-test")

        # Verify cleaned up
        assert manager.get_session("lifecycle-test") is None
        assert manager.get_heartbeat("lifecycle-test") is None
        assert manager.is_task_alive("lifecycle-test") is False
        assert manager.has_running_session() is False


class TestMarkSessionFailed:
    """Tests for marking sessions as failed."""

    def test_mark_session_failed_updates_status(self, manager):
        """Test mark_session_failed updates session status."""
        from backend.prompt_tuning.models import TuningSession

        session = TuningSession(session_id="failing", status="running")
        manager.set_session(session)

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_sm.return_value = mock_state_mgr

            manager.mark_session_failed("failing", "Test error")

            assert session.status == "failed"
            assert session.error_message == "Test error"
            mock_state_mgr.save_session.assert_called_once()

    def test_mark_session_failed_ignores_non_running(self, manager):
        """Test mark_session_failed ignores non-running sessions."""
        from backend.prompt_tuning.models import TuningSession

        session = TuningSession(session_id="completed", status="completed")
        manager.set_session(session)

        manager.mark_session_failed("completed", "Should not change")

        assert session.status == "completed"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
