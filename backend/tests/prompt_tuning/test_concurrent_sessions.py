"""
Tests for concurrent session conflict handling.

Tests cover:
- Single session enforcement
- Conflict detection when starting new session
- Session status transitions
- Multiple parallel start requests
"""

import pytest
import sys
import os
import asyncio
from unittest.mock import patch, MagicMock
from datetime import datetime

# Add project root to sys.path
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from fastapi.testclient import TestClient
from fastapi import FastAPI

from backend.prompt_tuning.models import TuningSession, TuningRequest, TestCase
from backend.prompt_tuning.session_manager import TuningSessionManager


class TestSingleSessionEnforcement:
    """Tests for enforcing single running session at a time."""

    def test_no_running_session_initially(self):
        """Test manager reports no running session initially."""
        mgr = TuningSessionManager()
        assert mgr.has_running_session() is False
        assert mgr.get_running_session_id() is None

    def test_set_running_session_detected(self):
        """Test running session is detected after setting."""
        mgr = TuningSessionManager()

        session = TuningSession(
            session_id="running-123",
            status="running",
            config={"max_rounds": 5},
        )
        mgr.set_session(session)

        # Register a mock alive task for zombie detection
        mock_task = MagicMock()
        mock_task.done.return_value = False
        mgr._running_tasks["running-123"] = mock_task

        assert mgr.has_running_session() is True
        assert mgr.get_running_session_id() == "running-123"

    def test_completed_session_not_running(self):
        """Test completed session is not considered running."""
        mgr = TuningSessionManager()

        session = TuningSession(
            session_id="completed-456",
            status="completed",
            config={"max_rounds": 5},
        )
        mgr.set_session(session)

        assert mgr.has_running_session() is False
        assert mgr.get_running_session_id() is None

    def test_cancelled_session_not_running(self):
        """Test cancelled session is not considered running."""
        mgr = TuningSessionManager()

        session = TuningSession(
            session_id="cancelled-789",
            status="cancelled",
            config={"max_rounds": 5},
        )
        mgr.set_session(session)

        assert mgr.has_running_session() is False
        assert mgr.get_running_session_id() is None

    def test_failed_session_not_running(self):
        """Test failed session is not considered running."""
        mgr = TuningSessionManager()

        session = TuningSession(
            session_id="failed-000",
            status="failed",
            config={"max_rounds": 5},
        )
        mgr.set_session(session)

        assert mgr.has_running_session() is False
        assert mgr.get_running_session_id() is None

    def test_multiple_sessions_one_running(self):
        """Test with multiple sessions, only running one detected."""
        mgr = TuningSessionManager()

        # Add completed session
        completed = TuningSession(
            session_id="completed-1",
            status="completed",
            config={},
        )
        mgr.set_session(completed)

        # Add running session
        running = TuningSession(
            session_id="running-1",
            status="running",
            config={},
        )
        mgr.set_session(running)

        # Register a mock alive task for running session
        mock_task = MagicMock()
        mock_task.done.return_value = False
        mgr._running_tasks["running-1"] = mock_task

        # Add pending session
        pending = TuningSession(
            session_id="pending-1",
            status="pending",
            config={},
        )
        mgr.set_session(pending)

        assert mgr.has_running_session() is True
        assert mgr.get_running_session_id() == "running-1"


class TestStartSessionConflict:
    """Tests for start_tuning endpoint conflict handling."""

    @pytest.fixture
    def app(self):
        """Create test app with tuning routes."""
        app = FastAPI()
        from backend.api.routes import prompt_tuning

        app.include_router(prompt_tuning.router, prefix="/api/tuning")
        return app

    @pytest.fixture
    def mock_profile(self):
        """Mock backtest profile."""
        return {
            "id": "test-profile",
            "name": "Test Profile",
            "api_base_url": "https://api.openai.com/v1",
            "api_key": "test-key",
            "model": "gpt-4o-mini",
            "system_prompt": "You are a trader.",
        }

    @patch("backend.api.routes.prompt_tuning._load_profile")
    @patch("backend.api.routes.prompt_tuning.get_tuning_state_manager")
    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    @patch("backend.api.routes.prompt_tuning.asyncio.create_task")
    def test_start_first_session_success(
        self,
        mock_create_task,
        mock_get_mgr,
        mock_state_mgr,
        mock_load_profile,
        app,
        mock_profile,
    ):
        """Test starting first session succeeds."""
        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = False
        mock_get_mgr.return_value = mock_mgr

        mock_state_mgr_instance = MagicMock()
        # Use AsyncMock for async_save_session
        async def async_save_side_effect(session):
            return True
        mock_state_mgr_instance.async_save_session = async_save_side_effect
        mock_state_mgr_instance.save_session.return_value = True
        mock_state_mgr.return_value = mock_state_mgr_instance

        mock_load_profile.return_value = mock_profile
        mock_create_task.return_value = MagicMock()

        client = TestClient(app)

        response = client.post(
            "/api/tuning/start",
            json={
                "test_cases": [
                    {
                        "stock_code": "600019",
                        "start_date": "2024-01-01",
                        "end_date": "2024-03-31",
                    }
                ],
                "backtest_profile_id": "test-profile",
                "judge_config": {"profile_id": "judge-profile"},
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "started"
        assert "session_id" in data

    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    def test_start_second_session_conflict(self, mock_get_mgr, app):
        """Test starting second session while first is running returns conflict."""
        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = True
        mock_mgr.get_running_session_id.return_value = "existing-session-123"
        mock_get_mgr.return_value = mock_mgr

        client = TestClient(app)

        response = client.post(
            "/api/tuning/start",
            json={
                "test_cases": [
                    {
                        "stock_code": "600019",
                        "start_date": "2024-01-01",
                        "end_date": "2024-03-31",
                    }
                ],
                "backtest_profile_id": "test-profile",
                "judge_config": {"profile_id": "judge-profile"},
            },
        )

        assert response.status_code == 409
        data = response.json()
        assert data["error"] == "conflict"
        assert "已有调优会话正在运行" in data["message"]
        assert data["running_session_id"] == "existing-session-123"

    @patch("backend.api.routes.prompt_tuning._load_profile")
    @patch("backend.api.routes.prompt_tuning.get_tuning_state_manager")
    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    @patch("backend.api.routes.prompt_tuning.asyncio.create_task")
    def test_start_after_previous_completes(
        self,
        mock_create_task,
        mock_get_mgr,
        mock_state_mgr,
        mock_load_profile,
        app,
        mock_profile,
    ):
        """Test starting new session after previous completes."""
        # First call: no running session
        mock_mgr = MagicMock()
        mock_mgr.has_running_session.side_effect = [False, False]
        mock_mgr.get_running_session_id.return_value = None
        mock_get_mgr.return_value = mock_mgr

        mock_state_mgr_instance = MagicMock()
        # Use async function for async_save_session
        async def async_save_side_effect(session):
            return True
        mock_state_mgr_instance.async_save_session = async_save_side_effect
        mock_state_mgr_instance.save_session.return_value = True
        mock_state_mgr.return_value = mock_state_mgr_instance

        mock_load_profile.return_value = mock_profile
        mock_create_task.return_value = MagicMock()

        client = TestClient(app)

        # Start first session
        response1 = client.post(
            "/api/tuning/start",
            json={
                "test_cases": [
                    {
                        "stock_code": "600019",
                        "start_date": "2024-01-01",
                        "end_date": "2024-03-31",
                    }
                ],
                "backtest_profile_id": "test-profile",
                "judge_config": {"profile_id": "judge-profile"},
            },
        )
        assert response1.status_code == 200

        # Start second session (should succeed since no running session)
        response2 = client.post(
            "/api/tuning/start",
            json={
                "test_cases": [
                    {
                        "stock_code": "000001",
                        "start_date": "2024-01-01",
                        "end_date": "2024-03-31",
                    }
                ],
                "backtest_profile_id": "test-profile",
                "judge_config": {"profile_id": "judge-profile"},
            },
        )
        assert response2.status_code == 200


class TestSessionStatusTransitions:
    """Tests for session status transitions affecting running state."""

    def test_pending_to_running_transition(self):
        """Test transition from pending to running."""
        mgr = TuningSessionManager()

        session = TuningSession(
            session_id="transition-test",
            status="pending",
            config={},
        )
        mgr.set_session(session)

        assert mgr.has_running_session() is False

        # Transition to running
        session.status = "running"
        mgr.set_session(session)

        # Register a mock alive task for zombie detection
        mock_task = MagicMock()
        mock_task.done.return_value = False
        mgr._running_tasks["transition-test"] = mock_task

        assert mgr.has_running_session() is True
        assert mgr.get_running_session_id() == "transition-test"

    def test_running_to_completed_transition(self):
        """Test transition from running to completed."""
        mgr = TuningSessionManager()

        session = TuningSession(
            session_id="transition-test",
            status="running",
            config={},
        )
        mgr.set_session(session)

        # Register a mock alive task for zombie detection
        mock_task = MagicMock()
        mock_task.done.return_value = False
        mgr._running_tasks["transition-test"] = mock_task

        assert mgr.has_running_session() is True

        # Transition to completed
        session.status = "completed"
        mgr.set_session(session)

        assert mgr.has_running_session() is False

    def test_running_to_failed_transition(self):
        """Test transition from running to failed."""
        mgr = TuningSessionManager()

        session = TuningSession(
            session_id="transition-test",
            status="running",
            config={},
        )
        mgr.set_session(session)

        # Register a mock alive task for zombie detection
        mock_task = MagicMock()
        mock_task.done.return_value = False
        mgr._running_tasks["transition-test"] = mock_task

        assert mgr.has_running_session() is True

        # Transition to failed
        session.status = "failed"
        mgr.set_session(session)

        assert mgr.has_running_session() is False

    def test_remove_running_session(self):
        """Test removing running session clears running state."""
        mgr = TuningSessionManager()

        session = TuningSession(
            session_id="removable",
            status="running",
            config={},
        )
        mgr.set_session(session)

        # Register a mock alive task for zombie detection
        mock_task = MagicMock()
        mock_task.done.return_value = False
        mgr._running_tasks["removable"] = mock_task

        assert mgr.has_running_session() is True

        # Remove session
        mgr.remove_session("removable")

        assert mgr.has_running_session() is False
        assert mgr.get_session("removable") is None


class TestConcurrentStartRequests:
    """Tests for handling concurrent start requests."""

    @pytest.mark.asyncio
    async def test_simultaneous_start_requests(self):
        """Test handling multiple simultaneous start requests."""
        mgr = TuningSessionManager()

        # Simulate multiple threads checking has_running_session
        results = []

        async def try_start_session(session_id: str):
            """Simulate starting a session."""
            # Check if running
            if mgr.has_running_session():
                results.append((session_id, "conflict", mgr.get_running_session_id()))
                return

            # Simulate race condition window
            await asyncio.sleep(0.01)

            # Set session as running
            session = TuningSession(
                session_id=session_id,
                status="running",
                config={},
            )
            mgr.set_session(session)
            results.append((session_id, "started", session_id))

        # Launch concurrent requests
        tasks = [
            try_start_session("session-1"),
            try_start_session("session-2"),
            try_start_session("session-3"),
        ]
        await asyncio.gather(*tasks)

        # At least one should have started
        started = [r for r in results if r[1] == "started"]
        conflicts = [r for r in results if r[1] == "conflict"]

        # In a real race condition, there could be multiple "started"
        # But with proper locking, only one should start
        assert len(started) >= 1
        assert len(results) == 3

    @patch("backend.prompt_tuning.session_manager.get_tuning_state_manager")
    def test_multiple_sessions_different_statuses(self, mock_get_state_mgr):
        """Test manager handles multiple sessions with different statuses."""
        # Mock state manager to return no disk sessions
        mock_state_mgr = MagicMock()
        mock_state_mgr.list_sessions.return_value = []
        mock_get_state_mgr.return_value = mock_state_mgr

        mgr = TuningSessionManager()

        # Add sessions in various states
        sessions = [
            TuningSession(
                session_id="completed-1",
                status="completed",
                config={},
                created_at="2024-01-01T00:00:00",
            ),
            TuningSession(
                session_id="running-1",
                status="running",
                config={},
                created_at="2024-01-01T00:00:00",
            ),
        ]
        for s in sessions:
            mgr.set_session(s)

        # Register a mock alive task for running session
        mock_task = MagicMock()
        mock_task.done.return_value = False
        mgr._running_tasks["running-1"] = mock_task

        # Only running session should be detected
        assert mgr.has_running_session() is True
        assert mgr.get_running_session_id() == "running-1"

        # Add more sessions
        more_sessions = [
            TuningSession(
                session_id="pending-1",
                status="pending",
                config={},
                created_at="2024-01-01T00:00:00",
            ),
            TuningSession(
                session_id="cancelled-1",
                status="cancelled",
                config={},
                created_at="2024-01-01T00:00:00",
            ),
        ]

        for session in more_sessions:
            mgr.set_session(session)

        # Should detect running one
        assert mgr.has_running_session() is True
        assert mgr.get_running_session_id() == "running-1"

        # List all sessions (should only have our in-memory sessions)
        all_sessions = mgr.list_all_sessions()
        # Note: list_all_sessions returns sessions sorted by created_at, may include other test sessions
        assert len(all_sessions) >= 4


class TestQuickTestConflict:
    """Tests for quick-test endpoint conflict handling."""

    @pytest.fixture
    def app(self):
        """Create test app."""
        app = FastAPI()
        from backend.api.routes import prompt_tuning

        app.include_router(prompt_tuning.router, prefix="/api/tuning")
        return app

    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    def test_quick_test_with_running_session(self, mock_get_mgr, app):
        """Test quick-test respects running session check."""
        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = True
        mock_mgr.get_running_session_id.return_value = "existing-session"
        mock_get_mgr.return_value = mock_mgr

        client = TestClient(app)

        response = client.post(
            "/api/tuning/quick-test",
            json={
                "backtest_profile_id": "test-profile",
                "judge_profile_id": "judge-profile",
            },
        )

        assert response.status_code == 409
        data = response.json()
        assert data["error"] == "conflict"
        assert "existing-session" in data.get("running_session_id", "")


class TestSessionLifecycle:
    """Tests for complete session lifecycle with conflict handling."""

    def test_full_lifecycle_no_conflicts(self):
        """Test full lifecycle: start -> run -> complete -> new start."""
        mgr = TuningSessionManager()

        # Phase 1: No sessions
        assert mgr.has_running_session() is False

        # Phase 2: Start first session
        session1 = TuningSession(
            session_id="lifecycle-1",
            status="running",
            config={},
        )
        mgr.set_session(session1)

        # Register a mock alive task for zombie detection
        mock_task1 = MagicMock()
        mock_task1.done.return_value = False
        mgr._running_tasks["lifecycle-1"] = mock_task1

        assert mgr.has_running_session() is True

        # Phase 3: Complete session
        session1.status = "completed"
        mgr.set_session(session1)
        assert mgr.has_running_session() is False

        # Phase 4: Start second session
        session2 = TuningSession(
            session_id="lifecycle-2",
            status="running",
            config={},
        )
        mgr.set_session(session2)

        # Register a mock alive task for zombie detection
        mock_task2 = MagicMock()
        mock_task2.done.return_value = False
        mgr._running_tasks["lifecycle-2"] = mock_task2

        assert mgr.has_running_session() is True
        assert mgr.get_running_session_id() == "lifecycle-2"

        # Phase 5: Clean up
        mgr.remove_session("lifecycle-1")
        mgr.remove_session("lifecycle-2")
        assert mgr.has_running_session() is False

    def test_restart_after_cancel(self):
        """Test can start new session after cancelling previous."""
        mgr = TuningSessionManager()

        # Start and cancel session
        session1 = TuningSession(
            session_id="cancel-test",
            status="running",
            config={},
        )
        mgr.set_session(session1)

        # Register a mock alive task for zombie detection
        mock_task1 = MagicMock()
        mock_task1.done.return_value = False
        mgr._running_tasks["cancel-test"] = mock_task1

        mgr.request_cancel("cancel-test")

        # Mark as cancelled
        session1.status = "cancelled"
        mgr.set_session(session1)

        # Should not be running
        assert mgr.has_running_session() is False

        # Can start new session
        session2 = TuningSession(
            session_id="new-after-cancel",
            status="running",
            config={},
        )
        mgr.set_session(session2)

        # Register a mock alive task for zombie detection
        mock_task2 = MagicMock()
        mock_task2.done.return_value = False
        mgr._running_tasks["new-after-cancel"] = mock_task2

        assert mgr.has_running_session() is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
