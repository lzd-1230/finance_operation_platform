"""
Unit tests for Prompt Tuning session recovery and process alive detection.

Tests for:
- is_process_alive_by_pid: Process alive detection via PID
- check_disk_session_process_alive: Disk session process validation
- recover_running_sessions: Server restart session recovery
- _recover_sessions_on_startup: Startup recovery initialization
"""

import pytest
import asyncio
import time
import sys
import os
import subprocess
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


class TestProcessAliveDetection:
    """Tests for is_process_alive_by_pid method."""

    def test_is_process_alive_by_pid_current_process(self, manager):
        """Test that current process PID returns True."""
        current_pid = os.getpid()
        assert manager.is_process_alive_by_pid(current_pid) is True

    def test_is_process_alive_by_pid_nonexistent_process(self, manager):
        """Test that non-existent PID returns False."""
        # Use a very large PID that's unlikely to exist
        nonexistent_pid = 9999999
        assert manager.is_process_alive_by_pid(nonexistent_pid) is False

    def test_is_process_alive_by_pid_with_subprocess(self, manager):
        """Test process alive detection with actual subprocess."""
        # Start a simple subprocess
        import platform

        if platform.system() == "Windows":
            proc = subprocess.Popen(
                ["timeout", "10"], creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
            )
        else:
            proc = subprocess.Popen(["sleep", "10"])

        try:
            # Process should be alive
            assert manager.is_process_alive_by_pid(proc.pid) is True

            # Terminate the process
            proc.terminate()
            proc.wait(timeout=5)

            # Process should now be dead
            # Small delay to ensure process is fully cleaned up
            time.sleep(0.1)
            assert manager.is_process_alive_by_pid(proc.pid) is False
        finally:
            # Ensure cleanup
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)

    def test_is_process_alive_by_pid_none_pid(self, manager):
        """Test that None PID raises TypeError.

        Note: The is_process_alive_by_pid method expects a valid PID.
        Callers should check for None before calling this method.
        The check_disk_session_process_alive method already handles None PID.
        """
        # psutil.pid_exists raises TypeError for None
        with pytest.raises(TypeError):
            manager.is_process_alive_by_pid(None)


class TestDiskSessionProcessAlive:
    """Tests for check_disk_session_process_alive method."""

    def test_check_disk_session_process_alive_with_pid(self, manager):
        """Test check_disk_session_process_alive with valid PID."""
        from backend.prompt_tuning.models import TuningSession

        current_pid = os.getpid()
        session = TuningSession(
            session_id="test-pid-session", status="running", pid=current_pid
        )

        assert manager.check_disk_session_process_alive(session) is True

    def test_check_disk_session_process_alive_without_pid(self, manager):
        """Test check_disk_session_process_alive with no PID."""
        from backend.prompt_tuning.models import TuningSession

        session = TuningSession(
            session_id="test-no-pid-session", status="running", pid=None
        )

        assert manager.check_disk_session_process_alive(session) is False

    def test_check_disk_session_process_alive_dead_pid(self, manager):
        """Test check_disk_session_process_alive with dead PID."""
        from backend.prompt_tuning.models import TuningSession

        session = TuningSession(
            session_id="test-dead-pid-session", status="running", pid=9999999
        )

        assert manager.check_disk_session_process_alive(session) is False


class TestStartupRecovery:
    """Tests for _recover_sessions_on_startup method."""

    def test_recover_sessions_on_startup_no_sessions(self, manager):
        """Test startup recovery with no sessions."""
        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = []
            mock_sm.return_value = mock_state_mgr

            # Should not raise any errors
            manager._recover_sessions_on_startup()

    def test_recover_sessions_on_startup_running_sessions(self, manager):
        """Test startup recovery finds running sessions."""
        from backend.prompt_tuning.models import TuningSession

        current_pid = os.getpid()
        session = TuningSession(
            session_id="running-at-startup", status="running", pid=current_pid
        )

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = [session]
            mock_sm.return_value = mock_state_mgr

            manager._recover_sessions_on_startup()
            # Method should run without errors and detect the running session
            # Actual recovery is handled by recover_running_sessions()

    def test_recover_sessions_on_startup_skips_empty_session_id(self, manager):
        """Test startup recovery skips corrupted sessions with empty session_id."""
        from backend.prompt_tuning.models import TuningSession

        # Create a corrupted session with empty session_id
        session = TuningSession(
            session_id="",  # Empty session_id
            status="running",
            pid=os.getpid(),
        )

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = [session]
            mock_sm.return_value = mock_state_mgr

            # Should not raise any errors
            manager._recover_sessions_on_startup()

    def test_recover_sessions_on_startup_handles_exception(self, manager):
        """Test startup recovery handles exceptions gracefully."""
        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_sm.side_effect = Exception("Database error")

            # Should not raise any errors, just log
            manager._recover_sessions_on_startup()


class TestRecoverRunningSessions:
    """Tests for recover_running_sessions async method."""

    @pytest.mark.asyncio
    async def test_recover_running_sessions_no_sessions(self, manager):
        """Test recovery with no sessions."""
        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = []
            mock_sm.return_value = mock_state_mgr

            recovered = await manager.recover_running_sessions()
            assert recovered == []

    @pytest.mark.asyncio
    async def test_recover_running_sessions_dead_process(self, manager):
        """Test recovery marks dead process sessions as failed."""
        from backend.prompt_tuning.models import TuningSession

        # Session with dead PID
        session = TuningSession(
            session_id="dead-process-session",
            status="running",
            pid=9999999,  # Non-existent PID
        )

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = [session]
            mock_state_mgr.load_session.return_value = session
            mock_sm.return_value = mock_state_mgr

            recovered = await manager.recover_running_sessions()

            # Should not recover dead process
            assert "dead-process-session" not in recovered
            # Session should be marked as failed
            assert session.status == "failed"
            assert "已终止" in session.error_message
            mock_state_mgr.save_session.assert_called()

    @pytest.mark.asyncio
    async def test_recover_running_sessions_no_pid(self, manager):
        """Test recovery marks sessions without PID as failed."""
        from backend.prompt_tuning.models import TuningSession

        session = TuningSession(
            session_id="no-pid-session", status="running", pid=None
        )

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = [session]
            mock_sm.return_value = mock_state_mgr

            recovered = await manager.recover_running_sessions()

            # Should not recover sessions without PID
            assert "no-pid-session" not in recovered
            assert session.status == "failed"
            assert "PID" in session.error_message
            mock_state_mgr.save_session.assert_called()

    @pytest.mark.asyncio
    async def test_recover_running_sessions_completed_status(self, manager):
        """Test recovery ignores completed sessions."""
        from backend.prompt_tuning.models import TuningSession

        session = TuningSession(
            session_id="completed-session", status="completed", pid=os.getpid()
        )

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = [session]
            mock_sm.return_value = mock_state_mgr

            recovered = await manager.recover_running_sessions()

            # Should not process completed sessions
            assert "completed-session" not in recovered

    @pytest.mark.asyncio
    async def test_recover_running_sessions_skips_empty_session_id(self, manager):
        """Test recovery skips corrupted sessions with empty session_id."""
        from backend.prompt_tuning.models import TuningSession

        # Create a corrupted session with empty session_id
        session = TuningSession(
            session_id="", status="running", pid=os.getpid()
        )

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = [session]
            mock_sm.return_value = mock_state_mgr

            recovered = await manager.recover_running_sessions()

            # Should skip corrupted sessions
            assert "" not in recovered

    @pytest.mark.asyncio
    async def test_recover_running_sessions_load_failure(self, manager):
        """Test recovery handles session load failure."""
        from backend.prompt_tuning.models import TuningSession

        session = TuningSession(
            session_id="load-fail-session", status="running", pid=os.getpid()
        )

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = [session]
            mock_state_mgr.load_session.return_value = None  # Load fails
            mock_sm.return_value = mock_state_mgr

            recovered = await manager.recover_running_sessions()

            # Should handle load failure gracefully
            assert "load-fail-session" not in recovered

    @pytest.mark.asyncio
    async def test_recover_running_sessions_with_alive_process(self, manager):
        """Test recovery restarts polling for alive process."""
        from backend.prompt_tuning.models import TuningSession

        current_pid = os.getpid()
        session = TuningSession(
            session_id="alive-process-session",
            status="running",
            pid=current_pid,
            config={"max_rounds": 3, "test_cases": []},
        )

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = [session]
            mock_state_mgr.load_session.return_value = session
            mock_sm.return_value = mock_state_mgr

            # Mock the _run_tuning_subprocess import
            mock_run_tuning = AsyncMock()
            with patch.dict(
                "sys.modules",
                {
                    "backend.api.routes.prompt_tuning": MagicMock(
                        _run_tuning_subprocess=mock_run_tuning,
                        get_tuning_session_manager=MagicMock(return_value=manager),
                    )
                },
            ):
                recovered = await manager.recover_running_sessions()

                # Should recover alive process session
                assert "alive-process-session" in recovered
                # Task should be registered
                assert "alive-process-session" in manager._running_tasks
                # Heartbeat should be set
                assert manager.get_heartbeat("alive-process-session") is not None
                mock_run_tuning.assert_called_with(
                    "alive-process-session", session, recover_existing=True
                )


class TestHasRunningSessionWithDisk:
    """Tests for has_running_session with disk sessions."""

    def test_has_running_session_checks_disk_sessions(self, manager):
        """Test has_running_session checks disk sessions."""
        from backend.prompt_tuning.models import TuningSession

        # Create a session with alive task (in memory)
        session = TuningSession(session_id="memory-session", status="running")
        manager.set_session(session)

        mock_task = MagicMock()
        mock_task.done.return_value = False
        manager._running_tasks["memory-session"] = mock_task

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            # No disk sessions
            mock_state_mgr.list_sessions.return_value = []
            mock_sm.return_value = mock_state_mgr

            assert manager.has_running_session() is True

    def test_has_running_session_disk_session_with_alive_task(self, manager):
        """Test has_running_session detects disk sessions with alive task."""
        from backend.prompt_tuning.models import TuningSession

        disk_session = TuningSession(
            session_id="disk-session", status="running", pid=os.getpid()
        )

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = [disk_session]
            mock_sm.return_value = mock_state_mgr

            # Disk session has no task registered, so is_task_alive returns False
            assert manager.has_running_session() is False

            # Register a task for it
            mock_task = MagicMock()
            mock_task.done.return_value = False
            manager._running_tasks["disk-session"] = mock_task

            assert manager.has_running_session() is True


class TestRecoverZombieSessions:
    """Tests for recover_zombie_sessions method."""

    def test_recover_zombie_sessions_marks_zombies_failed(self, manager):
        """Test recover_zombie_sessions marks zombie sessions as failed."""
        from backend.prompt_tuning.models import TuningSession

        # Create a zombie session (running but no task)
        zombie = TuningSession(
            session_id="zombie-to-recover", status="running", pid=None
        )

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = [zombie]
            mock_sm.return_value = mock_state_mgr

            recovered = manager.recover_zombie_sessions()

            assert "zombie-to-recover" in recovered
            assert zombie.status == "failed"
            assert "自动标记为失败" in zombie.error_message
            mock_state_mgr.save_session.assert_called()

    def test_recover_zombie_sessions_skips_empty_session_id(self, manager):
        """Test recover_zombie_sessions skips corrupted sessions."""
        from backend.prompt_tuning.models import TuningSession

        # Create a corrupted session with empty session_id
        corrupted = TuningSession(session_id="", status="running", pid=None)

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = [corrupted]
            mock_sm.return_value = mock_state_mgr

            recovered = manager.recover_zombie_sessions()

            # Should skip empty session_id
            assert "" not in recovered


class TestListAllSessions:
    """Tests for list_all_sessions method."""

    def test_set_session_skips_stale_overwrite(self, manager):
        """set_session should not overwrite newer snapshot with older updated_at."""
        from backend.prompt_tuning.models import TuningSession

        newer = TuningSession(
            session_id="same-id",
            status="running",
            updated_at="2026-02-23T14:00:31",
            current_round=11,
        )
        older = TuningSession(
            session_id="same-id",
            status="running",
            updated_at="2026-02-23T13:45:31",
            current_round=1,
        )

        manager.set_session(newer)
        manager.set_session(older)

        found = manager.get_session("same-id")
        assert found is not None
        assert found.current_round == 11
        assert found.updated_at == "2026-02-23T14:00:31"

    def test_list_all_sessions_merges_memory_and_disk(self, manager):
        """Test list_all_sessions merges memory and disk sessions."""
        from backend.prompt_tuning.models import TuningSession

        # Memory session
        memory_session = TuningSession(
            session_id="memory-only", status="completed"
        )
        manager.set_session(memory_session)

        # Disk session
        disk_session = TuningSession(session_id="disk-only", status="completed")

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = [disk_session]
            mock_sm.return_value = mock_state_mgr

            sessions = manager.list_all_sessions()

            session_ids = [s.session_id for s in sessions]
            assert "memory-only" in session_ids
            assert "disk-only" in session_ids

    def test_list_all_sessions_running_prefers_disk_without_timestamps(self, manager):
        """Test running sessions prefer persisted snapshot when timestamps are missing."""
        from backend.prompt_tuning.models import TuningSession

        # Create sessions with same ID but different status
        memory_session = TuningSession(
            session_id="same-id", status="running"
        )
        manager.set_session(memory_session)

        disk_session = TuningSession(
            session_id="same-id", status="completed"
        )

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = [disk_session]
            mock_sm.return_value = mock_state_mgr

            sessions = manager.list_all_sessions()

            # Find the session with same-id
            found = next(s for s in sessions if s.session_id == "same-id")
            # Disk version should take priority (avoid stale in-memory overwrite)
            assert found.status == "completed"

    def test_list_all_sessions_prefers_newer_updated_at(self, manager):
        """Test list_all_sessions chooses the fresher snapshot by updated_at."""
        from backend.prompt_tuning.models import TuningSession

        memory_session = TuningSession(
            session_id="same-id",
            status="completed",
            updated_at="2026-02-23T13:45:31",
        )
        manager.set_session(memory_session)

        disk_session = TuningSession(
            session_id="same-id",
            status="running",
            updated_at="2026-02-23T13:40:31",
        )

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = [disk_session]
            mock_sm.return_value = mock_state_mgr

            sessions = manager.list_all_sessions()
            found = next(s for s in sessions if s.session_id == "same-id")
            assert found.status == "completed"
            assert found.updated_at == "2026-02-23T13:45:31"

    def test_list_all_sessions_skips_empty_session_id(self, manager):
        """Test list_all_sessions skips corrupted sessions."""
        from backend.prompt_tuning.models import TuningSession

        # Corrupted session with empty session_id
        corrupted = TuningSession(session_id="", status="completed")

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = [corrupted]
            mock_sm.return_value = mock_state_mgr

            sessions = manager.list_all_sessions()

            # Should not include sessions with empty session_id
            session_ids = [s.session_id for s in sessions]
            assert "" not in session_ids


class TestCheckZombieSessionsWithDisk:
    """Tests for check_zombie_sessions with disk sessions."""

    def test_check_zombie_sessions_disk_session_dead_task(self, manager):
        """Test check_zombie_sessions detects zombie disk sessions."""
        from backend.prompt_tuning.models import TuningSession

        disk_session = TuningSession(
            session_id="disk-zombie", status="running", pid=9999999
        )

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = [disk_session]
            mock_sm.return_value = mock_state_mgr

            zombies = manager.check_zombie_sessions(timeout_seconds=300)

            # Disk session with no task registered should be zombie
            assert "disk-zombie" in zombies

    def test_check_zombie_sessions_disk_session_heartbeat_timeout(self, manager):
        """Test check_zombie_sessions detects disk sessions with stale heartbeat."""
        from backend.prompt_tuning.models import TuningSession

        disk_session = TuningSession(
            session_id="disk-stale-heartbeat", status="running", pid=os.getpid()
        )

        # Set heartbeat to long ago
        manager._last_heartbeat["disk-stale-heartbeat"] = time.time() - 600

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = [disk_session]
            mock_sm.return_value = mock_state_mgr

            zombies = manager.check_zombie_sessions(timeout_seconds=300)

            assert "disk-stale-heartbeat" in zombies

    def test_check_zombie_sessions_disk_alive_with_task(self, manager):
        """Test check_zombie_sessions does NOT mark disk sessions with alive task as zombie."""
        from backend.prompt_tuning.models import TuningSession

        disk_session = TuningSession(
            session_id="disk-alive", status="running", pid=os.getpid()
        )

        # Register an alive task and recent heartbeat
        mock_task = MagicMock()
        mock_task.done.return_value = False
        manager._running_tasks["disk-alive"] = mock_task
        manager._last_heartbeat["disk-alive"] = time.time()

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = [disk_session]
            mock_sm.return_value = mock_state_mgr

            zombies = manager.check_zombie_sessions(timeout_seconds=300)

            # Should NOT be zombie because task is alive
            assert "disk-alive" not in zombies


class TestGetSessionFallback:
    """Tests for get_session with disk fallback."""

    def test_get_session_from_memory(self, manager):
        """Test get_session returns session from memory."""
        from backend.prompt_tuning.models import TuningSession

        session = TuningSession(session_id="memory-session", status="completed")
        manager.set_session(session)

        result = manager.get_session("memory-session")
        assert result is not None
        assert result.session_id == "memory-session"

    def test_get_session_from_disk_fallback(self, manager):
        """Test get_session loads from disk if not in memory."""
        from backend.prompt_tuning.models import TuningSession

        disk_session = TuningSession(session_id="disk-session", status="completed")

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.load_session.return_value = disk_session
            mock_sm.return_value = mock_state_mgr

            result = manager.get_session("disk-session")
            assert result is not None
            assert result.session_id == "disk-session"
            # Should be cached in memory after load
            assert "disk-session" in manager._sessions

    def test_get_session_not_found(self, manager):
        """Test get_session returns None if not found."""
        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.load_session.return_value = None
            mock_sm.return_value = mock_state_mgr

            result = manager.get_session("nonexistent")
            assert result is None


class TestRemoveSession:
    """Tests for remove_session method."""

    def test_remove_session_comprehensive(self, manager):
        """Test remove_session cleans up all related state."""
        from backend.prompt_tuning.models import TuningSession

        session = TuningSession(session_id="remove-test", status="running")
        manager.set_session(session)
        manager._cancel_flags["remove-test"] = True
        manager._running_tasks["remove-test"] = MagicMock()
        manager._subprocesses["remove-test"] = MagicMock()
        manager._last_heartbeat["remove-test"] = time.time()

        manager.remove_session("remove-test")

        assert "remove-test" not in manager._sessions
        assert "remove-test" not in manager._cancel_flags
        assert "remove-test" not in manager._running_tasks
        assert "remove-test" not in manager._subprocesses
        assert "remove-test" not in manager._last_heartbeat

    def test_remove_session_nonexistent(self, manager):
        """Test remove_session handles non-existent session gracefully."""
        # Should not raise any errors
        manager.remove_session("nonexistent-session")


class TestGetRunningSessionIdWithDisk:
    """Tests for get_running_session_id with disk sessions."""

    def test_get_running_session_id_with_disk_session(self, manager):
        """Test get_running_session_id checks disk sessions too."""
        from backend.prompt_tuning.models import TuningSession

        # Create a disk session with alive task
        disk_session = TuningSession(
            session_id="disk-running", status="running", pid=os.getpid()
        )

        # Register an alive task
        mock_task = MagicMock()
        mock_task.done.return_value = False
        manager._running_tasks["disk-running"] = mock_task

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = [disk_session]
            mock_sm.return_value = mock_state_mgr

            # First set the session in memory
            manager.set_session(disk_session)

            result = manager.get_running_session_id()
            assert result == "disk-running"

    def test_get_running_session_id_disk_zombie(self, manager):
        """Test get_running_session_id returns None for disk zombie."""
        from backend.prompt_tuning.models import TuningSession

        # Create a disk session without task (zombie)
        disk_session = TuningSession(
            session_id="disk-zombie", status="running", pid=9999999
        )

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = [disk_session]
            mock_sm.return_value = mock_state_mgr

            result = manager.get_running_session_id()
            assert result is None


class TestRegisterSubprocess:
    """Tests for register_subprocess method."""

    def test_register_subprocess_sets_heartbeat(self, manager):
        """Test register_subprocess sets heartbeat and subprocess."""
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None  # Process is alive

        manager.register_subprocess("subprocess-session", mock_proc)

        assert manager._subprocesses.get("subprocess-session") == mock_proc
        assert manager._last_heartbeat.get("subprocess-session") is not None

    def test_is_task_alive_with_subprocess(self, manager):
        """Test is_task_alive correctly identifies alive subprocesses."""
        # No subprocess
        assert manager.is_task_alive("nonexistent") is False

        # Alive subprocess
        mock_alive = MagicMock()
        mock_alive.poll.return_value = None  # Process is alive
        manager._subprocesses["alive-subprocess"] = mock_alive
        assert manager.is_task_alive("alive-subprocess") is True

        # Dead subprocess
        mock_dead = MagicMock()
        mock_dead.poll.return_value = 0  # Process exited with code 0
        manager._subprocesses["dead-subprocess"] = mock_dead
        assert manager.is_task_alive("dead-subprocess") is False


class TestHasRunningSessionEdgeCases:
    """Tests for has_running_session edge cases."""

    def test_has_running_session_pending_with_task(self, manager):
        """Test has_running_session with pending status and alive task."""
        from backend.prompt_tuning.models import TuningSession

        session = TuningSession(session_id="pending-with-task", status="pending")
        manager.set_session(session)

        mock_task = MagicMock()
        mock_task.done.return_value = False
        manager._running_tasks["pending-with-task"] = mock_task

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = []
            mock_sm.return_value = mock_state_mgr

            assert manager.has_running_session() is True

    def test_has_running_session_exception_handling(self, manager):
        """Test has_running_session handles exceptions from disk check."""
        from backend.prompt_tuning.models import TuningSession

        session = TuningSession(session_id="memory-only", status="running")
        manager.set_session(session)

        mock_task = MagicMock()
        mock_task.done.return_value = False
        manager._running_tasks["memory-only"] = mock_task

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_sm.side_effect = Exception("Database error")

            # Should still work for memory sessions even if disk check fails
            assert manager.has_running_session() is True


class TestCheckZombieSessionsExceptionHandling:
    """Tests for check_zombie_sessions exception handling."""

    def test_check_zombie_sessions_disk_exception(self, manager):
        """Test check_zombie_sessions handles exceptions from disk check."""
        from backend.prompt_tuning.models import TuningSession

        session = TuningSession(session_id="zombie-test", status="running")
        manager.set_session(session)

        mock_task = MagicMock()
        mock_task.done.return_value = True  # Task is done = zombie
        manager._running_tasks["zombie-test"] = mock_task
        manager._last_heartbeat["zombie-test"] = time.time()

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            # First call succeeds for memory check, second fails for disk check
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.side_effect = Exception("Disk error")
            mock_sm.return_value = mock_state_mgr

            # Should still detect memory zombies even if disk check fails
            zombies = manager.check_zombie_sessions(timeout_seconds=300)
            assert "zombie-test" in zombies


class TestBroadcast:
    """Tests for broadcast method."""

    @pytest.mark.asyncio
    async def test_broadcast_to_websockets(self, manager):
        """Test broadcast sends message to WebSocket connections."""
        mock_ws = AsyncMock()
        mock_ws.send_json = AsyncMock()
        manager._websockets["broadcast-test"] = [mock_ws]

        # Mock the ws_manager import
        with patch.dict(
            "sys.modules",
            {
                "backend.api.routes.prompt_tuning": MagicMock(
                    get_tuning_ws_manager=MagicMock(
                        return_value=MagicMock(send_message=AsyncMock())
                    )
                )
            },
        ):
            await manager.broadcast("broadcast-test", {"type": "test", "data": "hello"})

            mock_ws.send_json.assert_called_once()

    @pytest.mark.asyncio
    async def test_broadcast_handles_disconnected_websocket(self, manager):
        """Test broadcast handles disconnected WebSocket gracefully."""
        mock_ws = AsyncMock()
        mock_ws.send_json = AsyncMock(side_effect=Exception("Connection closed"))
        manager._websockets["broadcast-test"] = [mock_ws]

        with patch.dict(
            "sys.modules",
            {
                "backend.api.routes.prompt_tuning": MagicMock(
                    get_tuning_ws_manager=MagicMock(
                        return_value=MagicMock(send_message=AsyncMock())
                    )
                )
            },
        ):
            # Should not raise exception
            await manager.broadcast("broadcast-test", {"type": "test"})

            # Disconnected WebSocket should be removed
            assert mock_ws not in manager._websockets.get("broadcast-test", [])

    @pytest.mark.asyncio
    async def test_broadcast_no_websockets(self, manager):
        """Test broadcast with no WebSocket connections."""
        # No websockets registered for this session
        with patch.dict(
            "sys.modules",
            {
                "backend.api.routes.prompt_tuning": MagicMock(
                    get_tuning_ws_manager=MagicMock(
                        return_value=MagicMock(send_message=AsyncMock())
                    )
                )
            },
        ):
            # Should not raise exception
            await manager.broadcast("no-ws-session", {"type": "test"})


class TestAddRemoveWebsocket:
    """Tests for WebSocket add/remove operations."""

    @pytest.mark.asyncio
    async def test_add_websocket(self, manager):
        """Test add_websocket adds connection to list."""
        mock_ws = AsyncMock()

        await manager.add_websocket("ws-test", mock_ws)

        assert "ws-test" in manager._websockets
        assert mock_ws in manager._websockets["ws-test"]

    @pytest.mark.asyncio
    async def test_add_websocket_no_duplicate(self, manager):
        """Test add_websocket doesn't add same WebSocket twice."""
        mock_ws = AsyncMock()

        await manager.add_websocket("ws-test", mock_ws)
        await manager.add_websocket("ws-test", mock_ws)

        # Should only be added once
        assert manager._websockets["ws-test"].count(mock_ws) == 1

    @pytest.mark.asyncio
    async def test_remove_websocket(self, manager):
        """Test remove_websocket removes connection."""
        mock_ws = AsyncMock()
        manager._websockets["remove-test"] = [mock_ws]

        await manager.remove_websocket("remove-test", mock_ws)

        assert mock_ws not in manager._websockets.get("remove-test", [])

    @pytest.mark.asyncio
    async def test_remove_websocket_cleans_empty_list(self, manager):
        """Test remove_websocket removes empty list."""
        mock_ws = AsyncMock()
        manager._websockets["clean-test"] = [mock_ws]

        await manager.remove_websocket("clean-test", mock_ws)

        assert "clean-test" not in manager._websockets


class TestCancelFlow:
    """Tests for cancel/stop flow."""

    def test_request_cancel_sets_flag(self, manager):
        """request_cancel should set the cancel flag."""
        mgr = manager
        mgr.request_cancel("cancel-test")
        assert mgr.is_cancelled("cancel-test") is True

    def test_is_cancelled_default_false(self, manager):
        """is_cancelled should return False by default."""
        mgr = manager
        assert mgr.is_cancelled("nonexistent") is False

    def test_clear_cancel(self, manager):
        """clear_cancel should remove the cancel flag."""
        mgr = manager
        mgr.request_cancel("clear-test")
        mgr.clear_cancel("clear-test")
        assert mgr.is_cancelled("clear-test") is False


class TestMarkSessionFailedDetailed:
    """Detailed tests for mark_session_failed."""

    def test_mark_session_failed_saves_to_db(self, manager):
        """Test mark_session_failed saves to database."""
        from backend.prompt_tuning.models import TuningSession

        session = TuningSession(session_id="fail-save-test", status="running")
        manager.set_session(session)

        mock_state_mgr = MagicMock()
        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_sm.return_value = mock_state_mgr

            manager.mark_session_failed("fail-save-test", "Test failure")

            mock_state_mgr.save_session.assert_called_once_with(session)

    def test_mark_session_failed_handles_save_exception(self, manager):
        """Test mark_session_failed handles save exception."""
        from backend.prompt_tuning.models import TuningSession

        session = TuningSession(session_id="fail-exception-test", status="running")
        manager.set_session(session)

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.save_session.side_effect = Exception("Save failed")
            mock_sm.return_value = mock_state_mgr

            # Should not raise exception
            manager.mark_session_failed("fail-exception-test", "Test failure")

            # Session should still be updated in memory
            assert session.status == "failed"


class TestRecoverZombieSessionsDetailed:
    """Detailed tests for recover_zombie_sessions."""

    def test_recover_zombie_sessions_updates_session_in_memory(self, manager):
        """Test recover_zombie_sessions updates session in memory."""
        from backend.prompt_tuning.models import TuningSession

        zombie = TuningSession(
            session_id="zombie-memory-update", status="running", pid=None
        )

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_sm:
            mock_state_mgr = MagicMock()
            mock_state_mgr.list_sessions.return_value = [zombie]
            mock_sm.return_value = mock_state_mgr

            manager.recover_zombie_sessions()

            # Check the session is updated in memory
            updated = manager.get_session("zombie-memory-update")
            assert updated is not None
            assert updated.status == "failed"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
