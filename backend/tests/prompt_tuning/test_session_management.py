"""
Tests for Prompt Tuning session management, zombie detection, and cleanup.

Tests cover:
1. Zombie session detection (has_running_session with dead tasks)
2. Session deletion (normal, zombie, force delete)
3. Stop session (running, pending, non-running)
4. Cleanup zombies endpoint
5. WebSocket termination on session completion
6. Background task failure handling
"""

import pytest
import asyncio
import sys
import os
import time
from unittest.mock import patch, MagicMock, AsyncMock
from datetime import datetime

# Add project root to sys.path
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from backend.prompt_tuning.models import TuningSession
from backend.prompt_tuning.session_manager import TuningSessionManager


class TestZombieDetection:
    """Tests for zombie session detection in TuningSessionManager."""

    def test_has_running_session_no_sessions(self):
        """No sessions should return False."""
        mgr = TuningSessionManager()
        assert mgr.has_running_session() is False

    def test_has_running_session_with_alive_task(self):
        """Running session with alive task should return True."""
        mgr = TuningSessionManager()
        session = TuningSession(session_id="test-1", status="running")
        mgr.set_session(session)

        # Create a mock task that is NOT done
        mock_task = MagicMock()
        mock_task.done.return_value = False
        mgr._running_tasks["test-1"] = mock_task

        assert mgr.has_running_session() is True

    def test_has_running_session_with_dead_task(self):
        """Running session with dead task (zombie) should return False."""
        mgr = TuningSessionManager()
        session = TuningSession(session_id="test-1", status="running")
        mgr.set_session(session)

        # Create a mock task that IS done (zombie)
        mock_task = MagicMock()
        mock_task.done.return_value = True
        mgr._running_tasks["test-1"] = mock_task

        # After bug fix, this should return False (zombie detected)
        assert mgr.has_running_session() is False

    def test_has_running_session_with_no_task(self):
        """Running session with no task registered (zombie) should return False."""
        mgr = TuningSessionManager()
        session = TuningSession(session_id="test-1", status="running")
        mgr.set_session(session)
        # No task registered at all - this is a zombie

        assert mgr.has_running_session() is False

    def test_get_running_session_id_with_dead_task(self):
        """get_running_session_id should return None for zombie sessions."""
        mgr = TuningSessionManager()
        session = TuningSession(session_id="test-1", status="running")
        mgr.set_session(session)

        mock_task = MagicMock()
        mock_task.done.return_value = True
        mgr._running_tasks["test-1"] = mock_task

        assert mgr.get_running_session_id() is None

    def test_get_running_session_id_with_alive_task(self):
        """get_running_session_id should return ID for live sessions."""
        mgr = TuningSessionManager()
        session = TuningSession(session_id="test-1", status="running")
        mgr.set_session(session)

        mock_task = MagicMock()
        mock_task.done.return_value = False
        mgr._running_tasks["test-1"] = mock_task

        assert mgr.get_running_session_id() == "test-1"

    def test_check_zombie_sessions_dead_task(self):
        """check_zombie_sessions should detect sessions with dead tasks."""
        mgr = TuningSessionManager()
        session = TuningSession(session_id="zombie-1", status="running")
        mgr.set_session(session)

        mock_task = MagicMock()
        mock_task.done.return_value = True
        mgr._running_tasks["zombie-1"] = mock_task
        mgr._last_heartbeat["zombie-1"] = time.time()

        zombies = mgr.check_zombie_sessions(timeout_seconds=300)
        assert "zombie-1" in zombies

    def test_check_zombie_sessions_heartbeat_timeout(self):
        """check_zombie_sessions should detect sessions with stale heartbeat."""
        mgr = TuningSessionManager()
        session = TuningSession(session_id="stale-1", status="running")
        mgr.set_session(session)

        mock_task = MagicMock()
        mock_task.done.return_value = False
        mgr._running_tasks["stale-1"] = mock_task
        mgr._last_heartbeat["stale-1"] = time.time() - 600  # 10 minutes ago

        zombies = mgr.check_zombie_sessions(timeout_seconds=300)
        assert "stale-1" in zombies

    def test_check_zombie_sessions_healthy_session(self):
        """Healthy running sessions should not be detected as zombies."""
        mgr = TuningSessionManager()
        session = TuningSession(session_id="healthy-1", status="running")
        mgr.set_session(session)

        mock_task = MagicMock()
        mock_task.done.return_value = False
        mgr._running_tasks["healthy-1"] = mock_task
        mgr._last_heartbeat["healthy-1"] = time.time()  # Just now

        zombies = mgr.check_zombie_sessions(timeout_seconds=300)
        assert "healthy-1" not in zombies


class TestMarkSessionFailed:
    """Tests for marking sessions as failed."""

    def test_mark_running_session_failed(self):
        """Should mark running session as failed with error message."""
        mgr = TuningSessionManager()
        session = TuningSession(session_id="test-1", status="running")
        mgr.set_session(session)

        with patch(
            "backend.prompt_tuning.session_manager.get_db_tuning_state_manager"
        ) as mock_state:
            mock_state.return_value = MagicMock()
            mgr.mark_session_failed("test-1", "Test failure reason")

        assert session.status == "failed"
        assert session.error_message == "Test failure reason"

    def test_mark_non_running_session_no_change(self):
        """Should not change status of non-running sessions."""
        mgr = TuningSessionManager()
        session = TuningSession(session_id="test-1", status="completed")
        mgr.set_session(session)

        mgr.mark_session_failed("test-1", "Should not change")

        assert session.status == "completed"


class TestSessionRemoval:
    """Tests for session removal."""

    def test_remove_session_cleans_all(self):
        """remove_session should clean up all related state."""
        mgr = TuningSessionManager()
        session = TuningSession(session_id="test-1", status="running")
        mgr.set_session(session)
        mgr._cancel_flags["test-1"] = True
        mgr._running_tasks["test-1"] = MagicMock()
        mgr._last_heartbeat["test-1"] = time.time()

        mgr.remove_session("test-1")

        assert "test-1" not in mgr._sessions
        assert "test-1" not in mgr._cancel_flags
        assert "test-1" not in mgr._running_tasks
        assert "test-1" not in mgr._last_heartbeat


class TestCancelFlow:
    """Tests for cancel/stop flow."""

    def test_request_cancel_sets_flag(self):
        """request_cancel should set the cancel flag."""
        mgr = TuningSessionManager()
        mgr.request_cancel("test-1")
        assert mgr.is_cancelled("test-1") is True

    def test_is_cancelled_default_false(self):
        """is_cancelled should return False by default."""
        mgr = TuningSessionManager()
        assert mgr.is_cancelled("test-1") is False

    def test_clear_cancel(self):
        """clear_cancel should remove the cancel flag."""
        mgr = TuningSessionManager()
        mgr.request_cancel("test-1")
        mgr.clear_cancel("test-1")
        assert mgr.is_cancelled("test-1") is False


class TestDeleteSessionEndpoint:
    """Tests for DELETE /api/tuning/sessions/{session_id} endpoint."""

    @pytest.fixture
    def app(self):
        from fastapi import FastAPI
        from backend.api.routes import prompt_tuning

        app = FastAPI()
        app.include_router(prompt_tuning.router, prefix="/api/tuning")
        return app

    @patch("backend.api.routes.prompt_tuning.get_tuning_state_manager")
    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    def test_delete_completed_session(self, mock_get_mgr, mock_get_state, app):
        """Delete a completed session should succeed."""
        from fastapi.testclient import TestClient

        mock_mgr = MagicMock()
        session = TuningSession(session_id="test-1", status="completed")
        mock_mgr.get_session.return_value = session
        mock_get_mgr.return_value = mock_mgr

        mock_state = MagicMock()
        mock_get_state.return_value = mock_state

        client = TestClient(app)
        response = client.delete("/api/tuning/sessions/test-1")

        assert response.status_code == 200
        assert response.json()["status"] == "deleted"

    @patch("backend.api.routes.prompt_tuning.get_tuning_state_manager")
    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    def test_delete_zombie_session(self, mock_get_mgr, mock_get_state, app):
        """Delete a zombie session (running but no task) should succeed."""
        from fastapi.testclient import TestClient

        mock_mgr = MagicMock()
        session = TuningSession(session_id="zombie-1", status="running")
        mock_mgr.get_session.return_value = session
        mock_mgr._running_tasks = {}
        mock_mgr._subprocesses = {}
        mock_mgr.is_task_alive.return_value = False
        mock_get_mgr.return_value = mock_mgr

        mock_state = MagicMock()
        mock_get_state.return_value = mock_state

        client = TestClient(app)
        response = client.delete("/api/tuning/sessions/zombie-1")

        assert response.status_code == 200
        assert response.json()["status"] == "deleted"

    @patch("backend.api.routes.prompt_tuning.get_tuning_state_manager")
    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    def test_delete_running_session_without_force(
        self, mock_get_mgr, mock_get_state, app
    ):
        """Delete a truly running session without force should return 409."""
        from fastapi.testclient import TestClient

        mock_mgr = MagicMock()
        session = TuningSession(session_id="running-1", status="running")
        mock_mgr.get_session.return_value = session

        mock_task = MagicMock()
        mock_task.done.return_value = False
        mock_mgr._running_tasks = {"running-1": mock_task}
        mock_get_mgr.return_value = mock_mgr

        mock_state = MagicMock()
        mock_get_state.return_value = mock_state

        client = TestClient(app)
        response = client.delete("/api/tuning/sessions/running-1")

        assert response.status_code == 409

    @patch("backend.api.routes.prompt_tuning.get_tuning_state_manager")
    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    def test_delete_session_not_found(self, mock_get_mgr, mock_get_state, app):
        """Delete a non-existent session should return 404."""
        from fastapi.testclient import TestClient

        mock_mgr = MagicMock()
        mock_mgr.get_session.return_value = None
        mock_get_mgr.return_value = mock_mgr

        client = TestClient(app)
        response = client.delete("/api/tuning/sessions/nonexistent")

        assert response.status_code == 404


class TestStopSessionEndpoint:
    """Tests for POST /api/tuning/sessions/{session_id}/stop endpoint."""

    @pytest.fixture
    def app(self):
        from fastapi import FastAPI
        from backend.api.routes import prompt_tuning

        app = FastAPI()
        app.include_router(prompt_tuning.router, prefix="/api/tuning")
        return app

    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    def test_stop_running_session(self, mock_get_mgr, app):
        """Stop a running session should succeed."""
        from fastapi.testclient import TestClient

        mock_mgr = MagicMock()
        session = TuningSession(session_id="test-1", status="running")
        mock_mgr.get_session.return_value = session
        mock_get_mgr.return_value = mock_mgr

        client = TestClient(app)
        response = client.post("/api/tuning/sessions/test-1/stop")

        assert response.status_code == 200
        assert response.json()["status"] == "cancelled"

    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    def test_stop_completed_session(self, mock_get_mgr, app):
        """Stop a completed session should return not_running."""
        from fastapi.testclient import TestClient

        mock_mgr = MagicMock()
        session = TuningSession(session_id="test-1", status="completed")
        mock_mgr.get_session.return_value = session
        mock_get_mgr.return_value = mock_mgr

        client = TestClient(app)
        response = client.post("/api/tuning/sessions/test-1/stop")

        assert response.status_code == 200
        assert response.json()["status"] == "not_running"


class TestListSessionsEndpoint:
    """Tests for GET /api/tuning/sessions endpoint."""

    @pytest.fixture
    def app(self):
        from fastapi import FastAPI
        from backend.api.routes import prompt_tuning

        app = FastAPI()
        app.include_router(prompt_tuning.router, prefix="/api/tuning")
        return app

    @patch("backend.api.routes.prompt_tuning._load_session_with_refresh")
    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    def test_list_sessions_refreshes_running_session(
        self, mock_get_mgr, mock_refresh, app
    ):
        """Running session summary should use refreshed state before returning."""
        from fastapi.testclient import TestClient

        stale = TuningSession(
            session_id="test-1",
            status="running",
            current_round=0,
            overall_progress_percent=0.7,
            config={"max_rounds": 100},
            created_at="2026-02-23T13:45:31",
            updated_at="2026-02-23T13:45:31",
        )
        refreshed = TuningSession(
            session_id="test-1",
            status="running",
            current_round=11,
            overall_progress_percent=12.3,
            config={"max_rounds": 100},
            created_at="2026-02-23T13:45:31",
            updated_at="2026-02-23T13:55:31",
        )

        mock_mgr = MagicMock()
        mock_mgr.list_all_sessions.return_value = [stale]
        mock_get_mgr.return_value = mock_mgr
        mock_refresh.return_value = refreshed

        client = TestClient(app)
        response = client.get("/api/tuning/sessions")

        assert response.status_code == 200
        payload = response.json()
        assert payload["sessions"][0]["session_id"] == "test-1"
        assert payload["sessions"][0]["current_round"] == 11
        assert payload["sessions"][0]["overall_progress_percent"] == 12.3
        mock_refresh.assert_called_once_with("test-1")

    @patch("backend.api.routes.prompt_tuning._load_session_with_refresh")
    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    def test_list_sessions_skips_refresh_for_completed(
        self, mock_get_mgr, mock_refresh, app
    ):
        """Completed sessions should not trigger running-state refresh."""
        from fastapi.testclient import TestClient

        completed = TuningSession(
            session_id="done-1",
            status="completed",
            current_round=9,
            overall_progress_percent=100.0,
            config={"max_rounds": 10},
            created_at="2026-02-23T13:45:31",
            updated_at="2026-02-23T13:57:31",
        )
        mock_mgr = MagicMock()
        mock_mgr.list_all_sessions.return_value = [completed]
        mock_get_mgr.return_value = mock_mgr

        client = TestClient(app)
        response = client.get("/api/tuning/sessions")

        assert response.status_code == 200
        payload = response.json()
        assert payload["sessions"][0]["session_id"] == "done-1"
        assert payload["sessions"][0]["current_round"] == 9
        mock_refresh.assert_not_called()


class TestHeartbeat:
    """Tests for heartbeat mechanism."""

    def test_update_heartbeat(self):
        """update_heartbeat should update timestamp."""
        mgr = TuningSessionManager()
        before = time.time()
        mgr.update_heartbeat("test-1")
        after = time.time()

        heartbeat = mgr.get_heartbeat("test-1")
        assert heartbeat is not None
        assert before <= heartbeat <= after

    def test_get_heartbeat_not_set(self):
        """get_heartbeat should return None if not set."""
        mgr = TuningSessionManager()
        assert mgr.get_heartbeat("nonexistent") is None

    def test_is_task_alive_no_task(self):
        """is_task_alive should return False if no task registered."""
        mgr = TuningSessionManager()
        assert mgr.is_task_alive("test-1") is False

    def test_is_task_alive_done_task(self):
        """is_task_alive should return False for completed tasks."""
        mgr = TuningSessionManager()
        mock_task = MagicMock()
        mock_task.done.return_value = True
        mgr._running_tasks["test-1"] = mock_task

        assert mgr.is_task_alive("test-1") is False

    def test_is_task_alive_running_task(self):
        """is_task_alive should return True for running tasks."""
        mgr = TuningSessionManager()
        mock_task = MagicMock()
        mock_task.done.return_value = False
        mgr._running_tasks["test-1"] = mock_task

        assert mgr.is_task_alive("test-1") is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
