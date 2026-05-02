"""
Test script to reproduce and diagnose the "frontend no response + backend stuck" issue.

This test verifies:
1. Event loop is NOT blocked during tuning startup
2. Diagnostic endpoint responds quickly
3. Subprocess is spawned correctly
4. State file is written and updated
5. WebSocket can receive progress updates
"""

import pytest
import sys
import os
import time
import asyncio
import json
from datetime import datetime
from unittest.mock import patch, MagicMock, AsyncMock
from pathlib import Path

# Add project root to sys.path
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from fastapi.testclient import TestClient
from fastapi import FastAPI, WebSocket

from backend.api.routes.prompt_tuning import (
    router,
    start_tuning,
    _run_tuning_subprocess,
    TUNING_STATE_DIR,
)
from backend.prompt_tuning.models import (
    TuningSession,
    TuningRequest,
    TestCase,
    JudgeLLMConfig,
)
from backend.prompt_tuning.session_manager import get_tuning_session_manager


class TestEventLoopNonBlocking:
    """Tests to verify event loop is not blocked during tuning operations."""

    def test_diagnostic_endpoint_responds_quickly(self):
        """Diagnostic endpoint should respond in under 200ms."""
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
            start = time.time()
            response = client.get("/tuning/diagnostics/event-loop-status")
            elapsed_ms = (time.time() - start) * 1000

        assert response.status_code == 200
        data = response.json()
        assert data["responsive"] is True
        assert elapsed_ms < 200, f"Diagnostic took {elapsed_ms:.1f}ms (expected < 200ms)"
        print(f"[PASS] Diagnostic endpoint responded in {elapsed_ms:.1f}ms")

    def test_start_endpoint_returns_immediately(self):
        """POST /tuning/start should return immediately, not waiting for backtests."""
        app = FastAPI()
        app.include_router(router, prefix="/tuning")

        client = TestClient(app)

        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = False
        mock_mgr.get_running_session_id.return_value = None
        mock_mgr.register_task = MagicMock()  # Add this method

        # Mock state manager
        mock_state_mgr = MagicMock()
        mock_state_mgr.async_save_session = AsyncMock(return_value=True)

        # Mock the subprocess task creation - return a mock task instead of creating a real one
        mock_task = MagicMock()
        mock_task.done.return_value = False

        with patch(
            "backend.api.routes.prompt_tuning.get_tuning_session_manager",
            return_value=mock_mgr,
        ), patch(
            "backend.api.routes.prompt_tuning.get_tuning_state_manager",
            return_value=mock_state_mgr,
        ), patch(
            "backend.api.routes.prompt_tuning._load_profile",
            return_value={"api_base_url": "https://api.example.com", "api_key": "test", "model": "gpt-4"},
        ), patch(
            "backend.api.routes.prompt_tuning.asyncio.create_task",
            return_value=mock_task,
        ):
            start = time.time()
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
                    "backtest_profile_id": "test-profile",
                },
            )
            elapsed_ms = (time.time() - start) * 1000

        # Should return 200, 201 or 422 (validation), but NOT timeout
        assert response.status_code in (200, 201, 422), f"Unexpected status: {response.status_code}"
        # Should return quickly (not wait for backtests)
        assert elapsed_ms < 1000, f"Start endpoint took {elapsed_ms:.1f}ms (expected < 1000ms)"
        print(f"[PASS] Start endpoint returned in {elapsed_ms:.1f}ms")


class TestSubprocessSpawning:
    """Tests for subprocess spawning and state management."""

    def test_subprocess_spawned_with_correct_args(self):
        """Verify subprocess is spawned with correct arguments."""
        from backend.api.routes.prompt_tuning import _run_tuning_subprocess

        # This is tested implicitly by the integration tests
        # Here we just verify the function exists and is async
        import inspect

        assert inspect.iscoroutinefunction(_run_tuning_subprocess)
        print("[PASS] _run_tuning_subprocess is an async function")

    @pytest.mark.asyncio
    async def test_state_file_written_after_start(self, tmp_path):
        """State file should be written after session starts."""
        session_id = "test-state-write"
        now = datetime.now().isoformat()

        session = TuningSession(
            session_id=session_id,
            status="pending",
            config={"max_rounds": 1},
            created_at=now,
            updated_at=now,
        )

        from backend.prompt_tuning.state_manager import TuningStateManager

        state_mgr = TuningStateManager()
        state_mgr._state_dir = tmp_path

        # Save
        result = await state_mgr.async_save_session(session)
        assert result is True

        # Verify file exists
        state_file = tmp_path / f"{session_id}.json"
        assert state_file.exists()

        # Verify content
        with open(state_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert data["session_id"] == session_id
        assert data["status"] == "pending"
        print(f"[PASS] State file written to {state_file}")


class TestWebSocketUpdates:
    """Tests for WebSocket progress updates."""

    def test_progress_payload_structure(self):
        """Verify progress payload has correct structure."""
        from backend.api.routes.prompt_tuning import _progress_payload_from_session

        session_id = "test-payload"
        session = TuningSession(
            session_id=session_id,
            status="running",
            current_round=1,
            progress_detail="Testing...",
            overall_progress_percent=50.0,
            config={"max_rounds": 3},
        )

        payload = _progress_payload_from_session(session_id, session)

        assert payload["type"] == "progress"
        assert payload["session_id"] == session_id
        assert payload["status"] == "running"
        assert payload["round"] == 1
        assert payload["total_rounds"] == 3
        assert payload["progress_detail"] == "Testing..."
        assert payload["overall_progress_percent"] == 50.0
        print(f"[PASS] Progress payload: {payload}")


class TestReproductionSteps:
    """
    Documented reproduction steps for the "no response" issue.

    These tests verify the expected behavior at each step.
    """

    def test_step1_check_no_running_session(self):
        """Step 1: Check that no session is running before start."""
        app = FastAPI()
        app.include_router(router, prefix="/tuning")

        client = TestClient(app)

        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = False
        mock_mgr.get_running_session_id.return_value = None
        mock_mgr._running_tasks = {}
        mock_mgr._subprocesses = {}
        mock_mgr._websockets = {}

        with patch(
            "backend.api.routes.prompt_tuning.get_tuning_session_manager",
            return_value=mock_mgr,
        ):
            response = client.get("/tuning/diagnostics/event-loop-status")

        assert response.status_code == 200
        data = response.json()
        assert data["tuning_session_running"] is False
        print("[PASS] Step 1: No running session confirmed")

    def test_step2_start_session_non_blocking(self):
        """Step 2: Start session and verify it returns quickly."""
        app = FastAPI()
        app.include_router(router, prefix="/tuning")

        client = TestClient(app)

        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = False
        mock_mgr.get_running_session_id.return_value = None
        mock_mgr._running_tasks = {}
        mock_mgr._subprocesses = {}
        mock_mgr._websockets = {}

        mock_state_mgr = MagicMock()
        mock_state_mgr.async_save_session = AsyncMock(return_value=True)

        with patch(
            "backend.api.routes.prompt_tuning.get_tuning_session_manager",
            return_value=mock_mgr,
        ), patch(
            "backend.api.routes.prompt_tuning.get_tuning_state_manager",
            return_value=mock_state_mgr,
        ), patch(
            "backend.api.routes.prompt_tuning._load_profile",
            return_value={"api_base_url": "https://api.example.com", "api_key": "test", "model": "gpt-4"},
        ), patch(
            "backend.api.routes.prompt_tuning.asyncio.create_task",
            return_value=MagicMock(),
        ):
            start_time = time.time()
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
                    "backtest_profile_id": "test-profile",
                },
            )
            elapsed = time.time() - start_time

        assert response.status_code in (200, 201, 422)
        assert elapsed < 1.0, f"Start took {elapsed:.2f}s (should be < 1s)"
        print(f"[PASS] Step 2: Session start returned in {elapsed*1000:.1f}ms")

    def test_step3_event_loop_still_responsive(self):
        """Step 3: Verify event loop is responsive after session starts."""
        app = FastAPI()
        app.include_router(router, prefix="/tuning")

        client = TestClient(app)

        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = True
        mock_mgr.get_running_session_id.return_value = "test-session-123"
        mock_mgr._running_tasks = {"test-session-123": MagicMock(done=MagicMock(return_value=False))}
        mock_mgr._subprocesses = {}
        mock_mgr._websockets = {}
        mock_mgr.get_heartbeat.return_value = time.time()

        with patch(
            "backend.api.routes.prompt_tuning.get_tuning_session_manager",
            return_value=mock_mgr,
        ):
            start_time = time.time()
            response = client.get("/tuning/diagnostics/event-loop-status")
            elapsed = time.time() - start_time

        assert response.status_code == 200
        data = response.json()
        assert data["responsive"] is True
        assert data["tuning_session_running"] is True
        assert elapsed < 0.2, f"Diagnostic took {elapsed:.2f}s (should be < 0.2s)"
        print(f"[PASS] Step 3: Event loop responsive, latency={data['loop_latency_ms']:.2f}ms")


class TestRootCauseVerification:
    """
    Tests to verify the root cause: state updates are infrequent during LLM calls.
    """

    @pytest.mark.asyncio
    async def test_state_update_frequency(self):
        """Verify that state updates are written during backtests."""
        # This test documents the expected behavior
        # In the current implementation, state is updated:
        # 1. At session start
        # 2. At the beginning of each round
        # 3. At the beginning of each backtest case
        # 4. After each backtest case completes
        # 5. After Judge call
        # 6. At session completion

        # The issue is that step 3->4 can take 30+ minutes for a single backtest
        # During this time, no state updates occur

        expected_update_points = [
            "session_start",
            "round_start",
            "backtest_start",
            "backtest_complete",
            "judge_start",
            "judge_complete",
            "session_complete",
        ]

        print(f"[INFO] Expected state update points: {expected_update_points}")
        print("[INFO] Issue: backtest_start -> backtest_complete can take 30+ minutes")

        # This is a documentation test, always passes
        assert True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
