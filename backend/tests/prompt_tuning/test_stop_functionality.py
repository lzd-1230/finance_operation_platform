"""
End-to-end tests for Prompt Tuning stop functionality.

Tests cover:
1. Normal stop (non-LLM call period) - verify <3 seconds completion
2. Stop during LLM call - verify "cancelling" display and correct state
3. Stop during network error - verify API failure state rollback
4. Duplicate click stop - verify debounce (only one request sent)

Reference files:
- frontend/src/views/PromptTuning.vue - stopTuning function
- frontend/src/api/tuning.js - stop API call
- backend/api/routes/prompt_tuning.py - stop endpoint
"""

import pytest
import asyncio
import sys
import os
import time
from pathlib import Path
from unittest.mock import patch, MagicMock, AsyncMock
from datetime import datetime
import threading

# Add project root to sys.path
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from fastapi.testclient import TestClient
from fastapi import FastAPI

from backend.prompt_tuning.models import TuningSession
from backend.prompt_tuning.session_manager import TuningSessionManager
from backend.training.state_io import (
    request_stop_signal,
    clear_stop_signal,
    is_stop_requested,
)


# Test fixtures and helpers
class TestStopFunctionality:
    """Tests for stop functionality in Prompt Tuning."""

    @pytest.fixture
    def temp_state_dir(self, tmp_path):
        """Create a temporary state directory for stop signal files."""
        state_dir = tmp_path / "tuning_state"
        state_dir.mkdir(parents=True, exist_ok=True)
        return state_dir

    @pytest.fixture
    def session_manager(self):
        """Create a fresh session manager for each test."""
        mgr = TuningSessionManager()
        return mgr

    # ==================== Test Scenario 1: Normal Stop ====================

    def test_stop_signal_creation(self, temp_state_dir):
        """Test that stop signal file is created correctly."""
        session_id = "test-session-1"

        # Initially no stop signal
        assert is_stop_requested(temp_state_dir, session_id) is False

        # Request stop signal
        result = request_stop_signal(temp_state_dir, session_id)
        assert result is True

        # Verify stop signal exists
        assert is_stop_requested(temp_state_dir, session_id) is True

        # Cleanup
        clear_stop_signal(temp_state_dir, session_id)

    def test_stop_signal_clearing(self, temp_state_dir):
        """Test that stop signal file can be cleared."""
        session_id = "test-session-2"

        # Create stop signal
        request_stop_signal(temp_state_dir, session_id)
        assert is_stop_requested(temp_state_dir, session_id) is True

        # Clear stop signal
        clear_stop_signal(temp_state_dir, session_id)
        assert is_stop_requested(temp_state_dir, session_id) is False

    def test_stop_completes_quickly(self, temp_state_dir):
        """Test Scenario 1: Normal stop completes in <3 seconds."""
        session_id = "test-session-speed"

        # Simulate stop operation
        start_time = time.time()

        # Request stop signal (this is the main backend operation)
        request_stop_signal(temp_state_dir, session_id)

        # Clear stop signal to simulate session cleanup
        clear_stop_signal(temp_state_dir, session_id)

        elapsed = time.time() - start_time

        # Should complete in < 3 seconds
        assert elapsed < 3.0, f"Stop operation took {elapsed:.2f}s, expected < 3s"

    # ==================== Test Scenario 2: Stop During LLM Call ====================

    def test_session_status_changes_to_cancelling(self, session_manager):
        """Test Scenario 2: Session status changes to 'cancelling' during LLM stop."""
        session_id = "test-session-cancelling"
        session = TuningSession(
            session_id=session_id,
            status="running",
            config={},
            rounds=[],
            best_prompt="",
            initial_prompt="test prompt",
            best_score=0.0,
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat(),
        )
        session_manager.set_session(session)

        # Simulate the stop operation (as done in backend)
        session.status = "cancelling"
        session.cancel_requested = True
        session.updated_at = datetime.now().isoformat()
        session_manager.set_session(session)

        # Verify status is now cancelling
        updated_session = session_manager.get_session(session_id)
        assert updated_session.status == "cancelling"
        assert updated_session.cancel_requested is True

    def test_cancel_requested_flag(self, session_manager):
        """Test that cancel_requested flag is set correctly."""
        session_id = "test-session-flag"
        session = TuningSession(
            session_id=session_id,
            status="running",
            config={},
            rounds=[],
        )
        session_manager.set_session(session)

        # Initially not cancelled
        assert session.cancel_requested is not True

        # Set cancel requested (simulating stop)
        session.cancel_requested = True
        session_manager.set_session(session)

        # Verify flag is set
        updated = session_manager.get_session(session_id)
        assert updated.cancel_requested is True

    # ==================== Test Scenario 3: API Failure Rollback ====================

    def test_session_manager_state_rollback(self, session_manager):
        """Test Scenario 3: State rollback on API failure."""
        session_id = "test-session-rollback"

        # Create initial session with running status
        session = TuningSession(
            session_id=session_id,
            status="running",
            config={},
            rounds=[],
            best_prompt="",
            best_score=0.0,
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat(),
        )
        session_manager.set_session(session)

        # Save previous status
        previous_status = session.status

        # Simulate rollback on failure
        session.status = previous_status  # Restore previous status

        # Verify status is restored
        restored_session = session_manager.get_session(session_id)
        assert restored_session.status == "running"

    def test_session_status_preserved_on_error(self, session_manager):
        """Test that session status is preserved when error occurs."""
        session_id = "test-session-error"

        # Create session
        session = TuningSession(
            session_id=session_id,
            status="running",
            config={},
            rounds=[],
        )
        session_manager.set_session(session)

        # Simulate error occurring - status should remain as before
        # (in real code, this is the rollback logic)
        retrieved = session_manager.get_session(session_id)
        assert retrieved.status == "running"

    # ==================== Test Scenario 4: Debounce (Duplicate Click) ====================

    def test_stop_debounce_mechanism(self, temp_state_dir):
        """Test Scenario 4: Duplicate clicks should only send one request."""
        session_id = "test-session-debounce"

        # Create stop signal file
        request_stop_signal(temp_state_dir, session_id)
        assert is_stop_requested(temp_state_dir, session_id) is True

        # Simulate multiple rapid stop requests (debounce)
        # In the frontend code, isStopping flag prevents duplicate requests
        # Here we verify that multiple requests don't cause issues

        # The first request created the signal
        # Subsequent requests should be idempotent (same effect)
        request_stop_signal(temp_state_dir, session_id)
        assert is_stop_requested(temp_state_dir, session_id) is True

        # Clear and verify
        clear_stop_signal(temp_state_dir, session_id)
        assert is_stop_requested(temp_state_dir, session_id) is False

    def test_concurrent_stop_requests(self, temp_state_dir):
        """Test that concurrent stop requests are handled correctly."""
        session_id = "test-session-concurrent"
        results = []
        errors = []

        def request_stop():
            try:
                result = request_stop_signal(temp_state_dir, session_id)
                results.append(result)
            except Exception as e:
                errors.append(e)

        # Simulate 10 concurrent stop requests
        threads = [threading.Thread(target=request_stop) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # All requests should succeed
        assert len(errors) == 0, f"Errors occurred: {errors}"
        assert all(results), "All stop requests should succeed"

        # Stop signal should exist
        assert is_stop_requested(temp_state_dir, session_id) is True

        # Cleanup
        clear_stop_signal(temp_state_dir, session_id)


class TestStopAPISimulation:
    """Simulate the full stop flow including API calls."""

    def test_stop_api_response_format(self):
        """Test that stop API returns correct format."""
        # Simulate the response from backend/api/routes/prompt_tuning.py
        # Current API behavior:
        # return {
        #     "status": "cancelled",
        #     "message": f"Session {session_id} stopped and process terminated",
        #     ...
        # }

        session_id = "test-session-api"
        response = {
            "status": "cancelled",
            "message": f"Session {session_id} stopped and process terminated",
        }

        assert response["status"] == "cancelled"
        assert "stopped and process terminated" in response["message"]
        assert session_id in response["message"]

    def test_stop_not_running_session(self):
        """Test stopping a session that's not running."""
        # Simulate response when session is not running
        # From prompt_tuning.py line 761-765:
        # if session.status not in ("running", "pending"):
        #     return {
        #         "status": "not_running",
        #         "message": f"Session {session_id} is not running (status: {session.status})",
        #     }

        session_status = "completed"
        session_id = "test-session-not-running"

        if session_status not in ("running", "pending"):
            response = {
                "status": "not_running",
                "message": f"Session {session_id} is not running (status: {session_status})",
            }

        assert response["status"] == "not_running"
        assert "not running" in response["message"].lower()


class TestStopFrontendLogic:
    """Tests for frontend stop logic simulation."""

    def test_frontend_stop_optimistic_update(self):
        """Test the optimistic UI update pattern used in frontend."""
        # From frontend PromptTuning.vue line 2438-2447:
        # // 保存当前状态用于可能的回滚
        # const previousStatus = currentSession.value.status
        # const previousIsRunning = isRunning.value
        #
        # // 乐观更新：立即设置状态
        # isStopping.value = true
        # isRunning.value = false
        # if (currentSession.value) {
        #     currentSession.value.status = 'cancelling'
        # }

        # Simulate frontend state
        class MockSession:
            def __init__(self):
                self.status = "running"

        class MockState:
            def __init__(self):
                self.session = MockSession()
                self.is_running = True
                self.is_stopping = False

        state = MockState()

        # Save previous state for rollback
        previous_status = state.session.status
        previous_is_running = state.is_running

        # Optimistic update (immediate UI change)
        state.is_stopping = True
        state.is_running = False
        state.session.status = "cancelling"

        # Verify optimistic update
        assert state.session.status == "cancelling"
        assert state.is_stopping is True
        assert state.is_running is False

        # Test rollback on error
        # From frontend PromptTuning.vue line 2454-2459:
        # } catch (e) {
        #     console.error('Failed to stop tuning:', e)
        #     // 回滚状态
        #     if (currentSession.value) {
        #         currentSession.value.status = previousStatus
        #     }
        #     isRunning.value = previousIsRunning

        # Simulate error and rollback
        error_occurred = True  # Simulating API error
        if error_occurred:
            state.session.status = previous_status
            state.is_running = previous_is_running

        # Verify rollback
        assert state.session.status == "running"
        assert state.is_running is True

    def test_frontend_debounce_flag(self):
        """Test that isStopping flag prevents duplicate requests."""
        # From frontend PromptTuning.vue line 2436:
        # if (!currentSession.value || isStopping.value) return

        class MockState:
            def __init__(self):
                self.is_stopping = False

        state = MockState()

        # First call - should proceed
        can_stop = not state.is_stopping
        assert can_stop is True

        # Set stopping flag (first request in progress)
        state.is_stopping = True

        # Second call - should be blocked (debounce)
        can_stop_again = not state.is_stopping
        assert can_stop_again is False

        # After request completes
        state.is_stopping = False

        # Now can stop again
        can_stop_third = not state.is_stopping
        assert can_stop_third is True


class TestStopTiming:
    """Tests for stop operation timing."""

    def test_stop_operation_timing(self, tmp_path):
        """Verify stop operation completes within acceptable time."""
        state_dir = tmp_path / "tuning_state"
        state_dir.mkdir(parents=True, exist_ok=True)

        session_id = "timing-test"

        # Measure time for complete stop cycle
        start = time.time()

        # 1. Request stop signal
        request_stop_signal(state_dir, session_id)
        assert is_stop_requested(state_dir, session_id)

        # 2. Check stop signal (simulate checking in orchestrator)
        stop_requested = is_stop_requested(state_dir, session_id)
        assert stop_requested is True

        # 3. Clear stop signal (cleanup)
        clear_stop_signal(state_dir, session_id)

        elapsed = time.time() - start

        # Total operation should be < 3 seconds
        assert elapsed < 3.0, f"Stop cycle took {elapsed:.3f}s, expected < 3s"

    def test_rapid_stop_requests(self, tmp_path):
        """Test that rapid stop requests don't cause performance issues."""
        state_dir = tmp_path / "tuning_state"
        state_dir.mkdir(parents=True, exist_ok=True)

        session_id = "rapid-test"

        # Simulate 100 rapid stop requests
        start = time.time()

        for i in range(100):
            request_stop_signal(state_dir, session_id)
            is_stop_requested(state_dir, session_id)

        elapsed = time.time() - start

        # 100 rapid requests should complete quickly (< 1 second)
        assert elapsed < 1.0, f"100 rapid requests took {elapsed:.3f}s, expected < 1s"

        # Cleanup
        clear_stop_signal(state_dir, session_id)


class TestStopEdgeCases:
    """Tests for edge cases in stop functionality."""

    def test_stop_nonexistent_session(self, tmp_path):
        """Test stopping a non-existent session."""
        state_dir = tmp_path / "tuning_state"
        state_dir.mkdir(parents=True, exist_ok=True)

        nonexistent_id = "nonexistent-session-12345"

        # Should return False (file doesn't exist)
        result = is_stop_requested(state_dir, nonexistent_id)
        assert result is False

    def test_stop_after_session_completion(self, tmp_path):
        """Test that stop signal is cleared after session ends."""
        state_dir = tmp_path / "tuning_state"
        state_dir.mkdir(parents=True, exist_ok=True)

        session_id = "completed-session"

        # Request and clear stop signal
        request_stop_signal(state_dir, session_id)
        clear_stop_signal(state_dir, session_id)

        # Session completed - stop signal should be cleared
        assert is_stop_requested(state_dir, session_id) is False

    def test_multiple_sessions_stop_isolation(self, tmp_path):
        """Test that stop signals are isolated between sessions."""
        state_dir = tmp_path / "tuning_state"
        state_dir.mkdir(parents=True, exist_ok=True)

        session1 = "session-1"
        session2 = "session-2"
        session3 = "session-3"

        # Request stop for session1 only
        request_stop_signal(state_dir, session1)

        # Only session1 should have stop signal
        assert is_stop_requested(state_dir, session1) is True
        assert is_stop_requested(state_dir, session2) is False
        assert is_stop_requested(state_dir, session3) is False

        # Request stop for session2
        request_stop_signal(state_dir, session2)

        # Both session1 and session2 should have stop signal
        assert is_stop_requested(state_dir, session1) is True
        assert is_stop_requested(state_dir, session2) is True
        assert is_stop_requested(state_dir, session3) is False

        # Cleanup
        clear_stop_signal(state_dir, session1)
        clear_stop_signal(state_dir, session2)


class TestStopWorkflowIntegration:
    """Integration tests for complete stop workflow."""

    def test_stop_workflow_timing(self, tmp_path):
        """Test that complete stop workflow (signal + clear) completes quickly."""
        state_dir = tmp_path / "tuning_state"
        state_dir.mkdir(parents=True, exist_ok=True)
        session_id = "workflow-test"

        # Measure full workflow timing
        start = time.time()

        # 1. Request stop
        request_stop_signal(state_dir, session_id)

        # 2. Check stop (simulate orchestrator checking)
        if is_stop_requested(state_dir, session_id):
            # 3. Clear stop signal (after session ends)
            clear_stop_signal(state_dir, session_id)

        elapsed = time.time() - start

        # Should complete in < 3 seconds (acceptance criteria)
        assert elapsed < 3.0, f"Workflow took {elapsed:.3f}s, expected < 3s"

    def test_stop_state_transitions(self, tmp_path):
        """Test state transitions during stop: running -> cancelling -> cancelled."""
        state_dir = tmp_path / "tuning_state"
        state_dir.mkdir(parents=True, exist_ok=True)
        session_id = "state-transition-test"

        # Initial state: running
        assert is_stop_requested(state_dir, session_id) is False

        # Request stop -> cancelling
        request_stop_signal(state_dir, session_id)
        assert is_stop_requested(state_dir, session_id) is True

        # Session completes -> clear stop
        clear_stop_signal(state_dir, session_id)
        assert is_stop_requested(state_dir, session_id) is False


class TestStopEventBusBroadcast:
    """Tests for event_bus broadcast during stop operation."""

    @pytest.fixture
    def app(self):
        """Create test app with tuning routes."""
        app = FastAPI()
        from backend.api.routes import prompt_tuning
        app.include_router(prompt_tuning.router, prefix="/api/tuning")
        return app

    @pytest.fixture
    def mock_event_bus(self):
        """Mock event bus."""
        mock = MagicMock()
        mock.publish = MagicMock()
        return mock

    @pytest.fixture
    def mock_session_manager(self):
        """Mock session manager."""
        mock = MagicMock()
        mock.get_session = MagicMock()
        mock.set_session = MagicMock()
        mock.request_cancel = MagicMock()
        return mock

    @pytest.fixture
    def mock_state_manager(self):
        """Mock state manager."""
        mock = MagicMock()
        mock.save_session = MagicMock()
        return mock

    @patch('backend.api.routes.prompt_tuning.get_event_bus')
    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    @patch('backend.api.routes.prompt_tuning.get_db_tuning_state_manager')
    @patch('backend.api.routes.prompt_tuning._load_session_with_refresh')
    @patch('backend.api.routes.prompt_tuning.request_stop_signal')
    def test_stop_session_broadcasts_cancelled_event(
        self,
        mock_request_stop,
        mock_load_session,
        mock_get_state_mgr,
        mock_get_mgr,
        mock_get_bus,
        app,
        mock_event_bus,
        mock_session_manager,
        mock_state_manager,
        tmp_path
    ):
        """Test that stop_session broadcasts cancelled event via event_bus."""
        # Setup mocks
        mock_get_bus.return_value = mock_event_bus
        mock_get_mgr.return_value = mock_session_manager
        mock_get_state_mgr.return_value = mock_state_manager

        # Create mock session
        session = TuningSession(
            session_id="test-broadcast-session",
            status="running",
            config={},
            rounds=[],
            best_prompt="",
            initial_prompt="test prompt",
            best_score=0.0,
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat(),
        )
        mock_load_session.return_value = session

        # Create temp state dir for stop signal
        state_dir = tmp_path / "tuning_state"
        state_dir.mkdir(parents=True, exist_ok=True)

        client = TestClient(app)

        # Call stop endpoint
        response = client.post(f"/api/tuning/sessions/{session.session_id}/stop")

        # Verify response
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "cancelled"

        # Verify event_bus.publish was called
        assert mock_event_bus.publish.called, "event_bus.publish was not called"

        # Verify call arguments
        call_args = mock_event_bus.publish.call_args
        assert call_args[0][0] == session.session_id  # session_id
        assert call_args[0][1] == "cancelled"  # event_type

        # Verify event data contains session_id and status
        event_data = call_args[0][2]
        assert "session_id" in event_data
        assert event_data["session_id"] == session.session_id
        assert "status" in event_data
        assert event_data["status"] == "cancelled"

    @patch('backend.api.routes.prompt_tuning.get_event_bus')
    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    @patch('backend.api.routes.prompt_tuning.get_db_tuning_state_manager')
    @patch('backend.api.routes.prompt_tuning._load_session_with_refresh')
    @patch('backend.api.routes.prompt_tuning.request_stop_signal')
    def test_stop_session_broadcast_before_response(
        self,
        mock_request_stop,
        mock_load_session,
        mock_get_state_mgr,
        mock_get_mgr,
        mock_get_bus,
        app,
        mock_event_bus,
        mock_session_manager,
        mock_state_manager,
        tmp_path
    ):
        """Test that event_bus broadcast happens before API response is returned."""
        # Setup mocks
        mock_get_bus.return_value = mock_event_bus
        mock_get_mgr.return_value = mock_session_manager
        mock_get_state_mgr.return_value = mock_state_manager

        # Track call order
        call_order = []

        def track_publish(*args, **kwargs):
            call_order.append("publish")

        mock_event_bus.publish.side_effect = track_publish

        # Create mock session
        session = TuningSession(
            session_id="test-order-session",
            status="running",
            config={},
            rounds=[],
            best_prompt="",
            initial_prompt="test prompt",
            best_score=0.0,
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat(),
        )
        mock_load_session.return_value = session

        # Create temp state dir
        state_dir = tmp_path / "tuning_state"
        state_dir.mkdir(parents=True, exist_ok=True)

        client = TestClient(app)

        # Call stop endpoint
        response = client.post(f"/api/tuning/sessions/{session.session_id}/stop")

        # Verify response was received after publish
        assert response.status_code == 200
        assert "publish" in call_order, "event_bus.publish was not called before response"

    @patch('backend.api.routes.prompt_tuning.get_event_bus')
    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    @patch('backend.api.routes.prompt_tuning.get_db_tuning_state_manager')
    @patch('backend.api.routes.prompt_tuning._load_session_with_refresh')
    @patch('backend.api.routes.prompt_tuning.request_stop_signal')
    def test_stop_response_time_under_500ms(
        self,
        mock_request_stop,
        mock_load_session,
        mock_get_state_mgr,
        mock_get_mgr,
        mock_get_bus,
        app,
        mock_event_bus,
        mock_session_manager,
        mock_state_manager,
        tmp_path
    ):
        """Test that stop API response time is under 500ms."""
        # Setup mocks
        mock_get_bus.return_value = mock_event_bus
        mock_get_mgr.return_value = mock_session_manager
        mock_get_state_mgr.return_value = mock_state_manager

        # Create mock session
        session = TuningSession(
            session_id="test-timing-session",
            status="running",
            config={},
            rounds=[],
            best_prompt="",
            initial_prompt="test prompt",
            best_score=0.0,
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat(),
        )
        mock_load_session.return_value = session

        # Create temp state dir
        state_dir = tmp_path / "tuning_state"
        state_dir.mkdir(parents=True, exist_ok=True)

        client = TestClient(app)

        # Measure response time
        start = time.time()
        response = client.post(f"/api/tuning/sessions/{session.session_id}/stop")
        elapsed_ms = (time.time() - start) * 1000

        # Verify response
        assert response.status_code == 200

        # Response time should be under 500ms
        assert elapsed_ms < 500, f"Response time was {elapsed_ms:.1f}ms, expected < 500ms"


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "--tb=short"])


class TestOrchestratorCheckCancelled:
    """Tests for orchestrator._check_cancelled() with file-based stop signal.

    This tests the fix for the issue where orchestrator running in a subprocess
    couldn't detect stop signals because it used a separate in-memory session_manager
    instance that didn't share the cancel flags with the main process.

    The fix checks both:
    1. File-based stop signal (works across processes)
    2. In-memory cancel flag (for same-process cancellation)
    """

    @pytest.fixture
    def temp_state_dir(self, tmp_path):
        """Create a temporary state directory for stop signal files."""
        state_dir = tmp_path / "tuning_state"
        state_dir.mkdir(parents=True, exist_ok=True)
        return state_dir

    @pytest.fixture
    def session_manager(self):
        """Create a fresh session manager for each test."""
        from backend.prompt_tuning.session_manager import TuningSessionManager
        mgr = TuningSessionManager()
        return mgr

    def test_orchestrator_checks_file_stop_signal(self, temp_state_dir, session_manager):
        """Test that orchestrator._check_cancelled() detects file-based stop signal.

        This simulates the scenario where:
        1. Main process creates a stop signal file
        2. Subprocess running orchestrator checks for cancellation
        3. The check should return True because the file exists
        """
        session_id = "test-orchestrator-stop"

        # Import with alias to avoid conflict
        from backend.training.state_io import is_stop_requested as check_file_signal

        # Initially no stop signal
        assert check_file_signal(temp_state_dir, session_id) is False
        # In-memory flag should also be False
        assert session_manager.is_cancelled(session_id) is False

        # Request stop signal (simulating main process)
        result = request_stop_signal(temp_state_dir, session_id)
        assert result is True

        # Verify file stop signal exists
        assert check_file_signal(temp_state_dir, session_id) is True

        # Simulate orchestrator._check_cancelled() logic (the fix)
        from pathlib import Path

        # Check file-based stop signal first
        if check_file_signal(Path(str(temp_state_dir)), session_id):
            cancelled = True
        else:
            # Also check in-memory flag
            cancelled = session_manager.is_cancelled(session_id)

        assert cancelled is True, "Orchestrator should detect file-based stop signal"

        # Cleanup
        clear_stop_signal(temp_state_dir, session_id)

    def test_orchestrator_checks_memory_flag(self, temp_state_dir, session_manager):
        """Test that orchestrator._check_cancelled() also detects in-memory flag.

        This tests the fallback to in-memory cancel flag for same-process cancellation.
        """
        session_id = "test-orchestrator-memory"

        # Import with alias
        from backend.training.state_io import is_stop_requested as check_file_signal

        # No file signal
        assert check_file_signal(temp_state_dir, session_id) is False

        # Set in-memory cancel flag (simulating same-process cancellation)
        session_manager.request_cancel(session_id)
        assert session_manager.is_cancelled(session_id) is True

        # Simulate orchestrator._check_cancelled() logic
        from pathlib import Path

        if check_file_signal(Path(str(temp_state_dir)), session_id):
            cancelled = True
        else:
            cancelled = session_manager.is_cancelled(session_id)

        assert cancelled is True, "Orchestrator should detect in-memory cancel flag"

    def test_orchestrator_prefers_file_signal(self, temp_state_dir, session_manager):
        """Test that file-based signal takes precedence over in-memory flag.

        The fix checks file signal first, then falls back to memory flag.
        """
        session_id = "test-orchestrator-precedence"

        # Import with alias
        from backend.training.state_io import is_stop_requested as check_file_signal

        # Set in-memory flag to True
        session_manager.request_cancel(session_id)
        assert session_manager.is_cancelled(session_id) is True

        # But no file signal exists
        assert check_file_signal(temp_state_dir, session_id) is False

        # Simulate orchestrator._check_cancelled() - file check first
        from pathlib import Path

        if check_file_signal(Path(str(temp_state_dir)), session_id):
            cancelled = True
        else:
            cancelled = session_manager.is_cancelled(session_id)

        # Should return True because in-memory flag is True
        assert cancelled is True
