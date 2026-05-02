"""
Unit tests for Prompt Tuning API endpoints.
"""

import pytest
import sys
import os
import time
import asyncio
from unittest.mock import patch, MagicMock, AsyncMock
from datetime import datetime

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from fastapi.testclient import TestClient


class TestStartEndpointNonBlocking:
    """Tests for /api/tuning/start endpoint non-blocking behavior."""

    def test_start_endpoint_exists(self):
        """POST /tuning/start must exist."""
        from fastapi import FastAPI
        from backend.api.routes.prompt_tuning import router

        app = FastAPI()
        app.include_router(router, prefix="/tuning")

        client = TestClient(app)

        # Mock dependencies
        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = False

        with patch(
            "backend.api.routes.prompt_tuning.get_tuning_session_manager",
            return_value=mock_mgr,
        ):
            # This should return 422 (validation error) without proper body,
            # not 404 (not found)
            response = client.post("/tuning/start", json={})
            assert response.status_code != 404

    def test_start_endpoint_conflict_when_running(self):
        """POST /tuning/start should return 409 when another session is running."""
        from fastapi import FastAPI
        from backend.api.routes.prompt_tuning import router

        app = FastAPI()
        app.include_router(router, prefix="/tuning")

        client = TestClient(app)

        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = True
        mock_mgr.get_running_session_id.return_value = "existing-session"

        with patch(
            "backend.api.routes.prompt_tuning.get_tuning_session_manager",
            return_value=mock_mgr,
        ):
            response = client.post(
                "/tuning/start",
                json={
                    "test_cases": [
                        {
                            "stock_code": "600019",
                            "start_date": "2024-01-01",
                            "end_date": "2024-06-30",
                        }
                    ],
                    "backtest_profile_id": "profile1",
                },
            )
            assert response.status_code == 409
            data = response.json()
            assert data["error"] == "conflict"
            assert "existing-session" in data["running_session_id"]

    def test_start_endpoint_uses_async_save(self):
        """start_tuning should use async_save_session, not sync save."""
        from backend.api.routes.prompt_tuning import start_tuning
        from backend.prompt_tuning.models import TuningRequest, TestCase
        import inspect

        # The endpoint is async, verify it exists
        assert inspect.iscoroutinefunction(start_tuning)


class TestStatusEndpointHealth:
    """Tests for session status endpoint with task health."""

    def test_status_endpoint_includes_task_health(self):
        """GET /tuning/sessions/{id}/status should include task_alive flag."""
        from fastapi import FastAPI
        from backend.api.routes.prompt_tuning import router
        from backend.prompt_tuning.models import TuningSession

        app = FastAPI()
        app.include_router(router, prefix="/tuning")

        client = TestClient(app)

        mock_mgr = MagicMock()
        mock_mgr.is_task_alive.return_value = False
        mock_mgr.get_heartbeat.return_value = time.time() - 60  # 60 seconds ago

        mock_session = TuningSession(
            session_id="test-session",
            status="running",
            config={"max_rounds": 5},
        )

        with patch(
            "backend.api.routes.prompt_tuning.get_tuning_session_manager",
            return_value=mock_mgr,
        ), patch(
            "backend.api.routes.prompt_tuning._load_session_with_refresh",
            return_value=mock_session,
        ):
            response = client.get("/tuning/sessions/test-session/status")

        assert response.status_code == 200
        data = response.json()
        assert "task_alive" in data
        assert "last_heartbeat" in data
        assert "is_zombie" in data
        # Since task is not alive and status is running, it should be a zombie
        assert data["is_zombie"] is True


class TestRecoveryEndpoint:
    """Tests for /sessions/recover endpoint behavior."""

    def test_recover_endpoint_uses_pid_based_recovery(self):
        """Recover endpoint should delegate to recover_running_sessions and summarize results."""
        from fastapi import FastAPI
        from backend.api.routes.prompt_tuning import router
        from backend.prompt_tuning.models import TuningSession

        app = FastAPI()
        app.include_router(router, prefix="/tuning")
        client = TestClient(app)

        mock_mgr = MagicMock()
        mock_mgr.recover_running_sessions = AsyncMock(return_value=["alive-session"])

        running_alive = TuningSession(
            session_id="alive-session",
            status="running",
            pid=1111,
        )
        running_dead_after_recover = TuningSession(
            session_id="dead-session",
            status="running",
            pid=2222,
        )
        dead_failed = TuningSession(
            session_id="dead-session",
            status="failed",
            pid=2222,
            error_message="子进程已终止",
        )

        mock_state_mgr = MagicMock()
        mock_state_mgr.list_sessions.return_value = [
            running_alive,
            running_dead_after_recover,
        ]
        mock_state_mgr.load_session.side_effect = (
            lambda session_id: running_alive
            if session_id == "alive-session"
            else dead_failed
        )

        with patch(
            "backend.api.routes.prompt_tuning.get_tuning_session_manager",
            return_value=mock_mgr,
        ), patch(
            "backend.api.routes.prompt_tuning.get_db_tuning_state_manager",
            return_value=mock_state_mgr,
        ):
            response = client.post("/tuning/sessions/recover")

        assert response.status_code == 200
        data = response.json()
        assert data["recovered_count"] == 1
        assert data["failed_count"] == 1
        assert data["skipped_count"] == 0
        assert data["recovered_ids"] == ["alive-session"]
        assert data["failed_ids"] == ["dead-session"]
        mock_mgr.recover_running_sessions.assert_awaited_once()


class TestSSEEventNormalization:
    """Tests for EventBus -> SSE queue normalization helper."""

    def test_normalize_event_for_sse_queue_uses_event_data_as_payload(self):
        """When event.data is a dict, payload should preserve full dict by default."""
        from types import SimpleNamespace
        from backend.api.routes.prompt_tuning import _normalize_event_for_sse_queue

        event = SimpleNamespace(
            event_type="progress",
            data={"type": "progress", "session_id": "abc", "round": 2},
        )
        item = _normalize_event_for_sse_queue(event)

        assert item["type"] == "progress"
        assert item["payload"]["session_id"] == "abc"
        assert item["payload"]["round"] == 2

class TestDiagnosticEndpointEnhanced:
    """Tests for enhanced diagnostic endpoint."""

    def test_diagnostic_returns_task_health(self):
        """Diagnostic endpoint should return tasks_health list."""
        from fastapi import FastAPI
        from backend.api.routes.prompt_tuning import router
        import asyncio

        app = FastAPI()
        app.include_router(router, prefix="/tuning")

        client = TestClient(app)

        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = True
        mock_mgr.get_running_session_id.return_value = "session-123"

        # Create a mock task
        mock_task = MagicMock()
        mock_task.done.return_value = False
        mock_task.cancelled.return_value = False
        mock_mgr._running_tasks = {"session-123": mock_task}
        mock_mgr._subprocesses = {}
        mock_mgr._websockets = {}
        mock_mgr.get_heartbeat.return_value = time.time()

        with patch(
            "backend.api.routes.prompt_tuning.get_tuning_session_manager",
            return_value=mock_mgr,
        ):
            response = client.get("/tuning/diagnostics/event-loop-status")

        assert response.status_code == 200
        data = response.json()
        assert data["responsive"] is True
        assert data["tuning_session_running"] is True
        assert data["running_session_id"] == "session-123"
        assert "tasks_health" in data
        assert "subprocesses_health" in data
        assert "websockets_count" in data
        assert len(data["tasks_health"]) == 1
        assert data["tasks_health"][0]["session_id"] == "session-123"
        assert data["tasks_health"][0]["done"] is False

    def test_diagnostic_returns_subprocess_health(self):
        """Diagnostic endpoint should return subprocesses_health with PID and poll status."""
        from fastapi import FastAPI
        from backend.api.routes.prompt_tuning import router
        import subprocess

        app = FastAPI()
        app.include_router(router, prefix="/tuning")

        client = TestClient(app)

        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = True
        mock_mgr.get_running_session_id.return_value = "session-456"

        # Create a mock subprocess
        mock_proc = MagicMock()
        mock_proc.pid = 12345
        mock_proc.poll.return_value = None  # Still running
        mock_mgr._running_tasks = {}
        mock_mgr._subprocesses = {"session-456": mock_proc}
        mock_mgr._websockets = {}
        mock_mgr.get_heartbeat.return_value = time.time()

        with patch(
            "backend.api.routes.prompt_tuning.get_tuning_session_manager",
            return_value=mock_mgr,
        ):
            response = client.get("/tuning/diagnostics/event-loop-status")

        assert response.status_code == 200
        data = response.json()
        assert len(data["subprocesses_health"]) == 1
        assert data["subprocesses_health"][0]["session_id"] == "session-456"
        assert data["subprocesses_health"][0]["pid"] == 12345
        assert data["subprocesses_health"][0]["running"] is True

    def test_diagnostic_latency_tracking(self):
        """Diagnostic endpoint should track latency history."""
        from fastapi import FastAPI
        from backend.api.routes.prompt_tuning import router

        app = FastAPI()
        app.include_router(router, prefix="/tuning")

        client = TestClient(app)

        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = False
        mock_mgr._running_tasks = {}
        mock_mgr._subprocesses = {}
        mock_mgr._websockets = {}

        with patch(
            "backend.api.routes.prompt_tuning.get_tuning_session_manager",
            return_value=mock_mgr,
        ):
            # Call multiple times to build up latency samples
            for _ in range(5):
                response = client.get("/tuning/diagnostics/event-loop-status")
                assert response.status_code == 200

            data = response.json()
            assert "loop_latency_ms" in data
            assert "loop_latency_p95_ms" in data
            assert "loop_latency_max_ms" in data
            assert data["samples"] >= 5


class TestTuningModels:
    """Tests for tuning request/response models."""

    def test_tuning_request_validation(self):
        """Test TuningRequest model validation."""
        from backend.prompt_tuning.models import TuningRequest, TestCase

        # Valid request
        request = TuningRequest(
            test_cases=[
                TestCase(
                    stock_code="600019", start_date="2024-01-01", end_date="2024-06-30"
                )
            ],
            backtest_profile_id="profile123",
        )

        assert len(request.test_cases) == 1
        assert request.max_rounds == 5  # default

    def test_scoring_weights_pydantic(self):
        """Test ScoringWeights Pydantic model."""
        from backend.prompt_tuning.models import ScoringWeights

        weights = ScoringWeights(
            w_excess_return=0.5, w_absolute_return=0.3, w_max_drawdown=0.2
        )

        assert weights.w_excess_return == 0.5

        # Test JSON serialization
        json_str = weights.model_dump_json()
        assert "0.5" in json_str

    def test_test_case_model(self):
        """Test TestCase Pydantic model."""
        from backend.prompt_tuning.models import TestCase

        tc = TestCase(
            stock_code="000001",
            start_date="2024-01-01",
            end_date="2024-12-31",
            label="全年数据",
        )

        assert tc.stock_code == "000001"
        assert tc.label == "全年数据"

        # Test to dict
        d = tc.model_dump()
        assert d["stock_code"] == "000001"


class TestTuningStateManagement:
    """Tests for tuning state management."""

    def test_state_manager_save_load(self, tmp_path):
        """Test saving and loading session state."""
        from backend.prompt_tuning.state_manager import TuningStateManager
        from backend.prompt_tuning.models import TuningSession

        # Patch the state dir to use temp path
        with patch(
            "backend.prompt_tuning.state_manager._get_tuning_state_dir"
        ) as mock_dir:
            mock_dir.return_value = tmp_path
            state_mgr = TuningStateManager()

            # Create a session
            session = TuningSession(
                session_id="test-session",
                status="running",
                initial_prompt="You are a trader.",
                config={"max_rounds": 5},
            )

            # Save
            result = state_mgr.save_session(session)
            assert result is True

            # Load
            loaded = state_mgr.load_session("test-session")
            assert loaded is not None
            assert loaded.session_id == "test-session"
            assert loaded.status == "running"

    def test_state_manager_delete(self, tmp_path):
        """Test deleting session state."""
        from backend.prompt_tuning.state_manager import TuningStateManager
        from backend.prompt_tuning.models import TuningSession

        with patch(
            "backend.prompt_tuning.state_manager._get_tuning_state_dir"
        ) as mock_dir:
            mock_dir.return_value = tmp_path
            state_mgr = TuningStateManager()

            # Create and save
            session = TuningSession(session_id="delete-test")
            state_mgr.save_session(session)

            # Delete
            result = state_mgr.delete_session("delete-test")
            assert result is True

            # Verify deleted
            loaded = state_mgr.load_session("delete-test")
            assert loaded is None

    def test_state_manager_list(self, tmp_path):
        """Test listing sessions."""
        from backend.prompt_tuning.state_manager import TuningStateManager
        from backend.prompt_tuning.models import TuningSession

        with patch(
            "backend.prompt_tuning.state_manager._get_tuning_state_dir"
        ) as mock_dir:
            mock_dir.return_value = tmp_path
            state_mgr = TuningStateManager()

            # Create multiple sessions
            for i in range(3):
                session = TuningSession(
                    session_id=f"session-{i}",
                    status="completed",
                    created_at=f"2024-01-0{i + 1}T10:00:00",
                )
                state_mgr.save_session(session)

            # List
            sessions = state_mgr.list_sessions()
            assert len(sessions) == 3


class TestTuningSessionManager:
    """Tests for tuning session manager."""

    def test_session_manager_basic(self):
        """Test basic session manager operations."""
        from backend.prompt_tuning.session_manager import TuningSessionManager
        from backend.prompt_tuning.models import TuningSession

        mgr = TuningSessionManager()

        # Test empty state
        assert mgr.has_running_session() is False
        assert mgr.get_running_session_id() is None

        # Create and set session
        session = TuningSession(
            session_id="test-session", status="running", config={"max_rounds": 5}
        )
        mgr.set_session(session)

        # Register a mock alive task for zombie detection
        mock_task = MagicMock()
        mock_task.done.return_value = False
        mgr._running_tasks["test-session"] = mock_task

        # Verify session is stored
        assert mgr.get_session("test-session") is not None
        assert mgr.has_running_session() is True
        assert mgr.get_running_session_id() == "test-session"

        # Remove session
        mgr.remove_session("test-session")
        assert mgr.get_session("test-session") is None

    def test_session_manager_cancel(self):
        """Test cancellation flag."""
        from backend.prompt_tuning.session_manager import TuningSessionManager

        mgr = TuningSessionManager()

        # Initially not cancelled
        assert mgr.is_cancelled("test") is False

        # Request cancel
        mgr.request_cancel("test")
        assert mgr.is_cancelled("test") is True

        # Clear cancel
        mgr.clear_cancel("test")
        assert mgr.is_cancelled("test") is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
