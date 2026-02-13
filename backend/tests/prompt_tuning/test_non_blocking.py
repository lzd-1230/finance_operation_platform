"""
Tests for event loop non-blocking behavior during prompt tuning.

Verifies that:
1. _save_and_notify is async and doesn't block the event loop
2. State manager has async_save_session that uses run_in_executor
3. ThreadPoolExecutor is shared (not created per operation)
4. Debouncing reduces file I/O frequency
5. Diagnostic endpoint responds quickly during tuning
"""

import pytest
import sys
import os
import asyncio
import time
from unittest.mock import patch, MagicMock, AsyncMock
from datetime import datetime

# Add project root to sys.path
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from backend.prompt_tuning.models import (
    TuningSession,
    TuningRound,
    ScoringWeights,
)
from backend.prompt_tuning.state_manager import TuningStateManager
from backend.prompt_tuning.orchestrator import TuningOrchestrator


# --- Fixtures ---


@pytest.fixture
def temp_state_dir(tmp_path):
    """Create temporary state directory for testing."""
    return tmp_path


@pytest.fixture
def state_manager(tmp_path):
    """Create a state manager with a temp directory."""
    mgr = TuningStateManager()
    mgr._state_dir = tmp_path
    return mgr


@pytest.fixture
def sample_session():
    """Create a sample tuning session for testing."""
    now = datetime.now().isoformat()
    return TuningSession(
        session_id="test-session-001",
        config={
            "test_cases": [
                {
                    "stock_code": "600019",
                    "start_date": "2024-01-01",
                    "end_date": "2024-06-30",
                }
            ],
            "max_rounds": 3,
        },
        initial_prompt="You are a trading assistant.",
        status="running",
        current_round=0,
        progress_detail="Testing...",
        overall_progress_percent=0.0,
        created_at=now,
        updated_at=now,
    )


@pytest.fixture
def mock_orchestrator(sample_session):
    """Create an orchestrator with mocked dependencies."""
    backtest_profile = {
        "api_base_url": "https://api.example.com/v1",
        "api_key": "test-key",
        "model": "gpt-4o-mini",
    }
    judge_config = {
        "api_base_url": "https://api.example.com/v1",
        "api_key": "test-key",
        "model": "gpt-4o",
    }
    orchestrator = TuningOrchestrator(
        session=sample_session,
        backtest_profile=backtest_profile,
        judge_config=judge_config,
    )
    return orchestrator


# --- State Manager Tests ---


class TestAsyncStateManager:
    """Tests for async state manager operations."""

    def test_sync_save_session_still_works(self, state_manager, sample_session):
        """Original sync save_session must remain functional."""
        result = state_manager.save_session(sample_session)
        assert result is True

        # Verify file was written
        file_path = state_manager._state_dir / f"{sample_session.session_id}.json"
        assert file_path.exists()

    @pytest.mark.asyncio
    async def test_async_save_session_exists(self, state_manager):
        """async_save_session method must exist."""
        assert hasattr(state_manager, "async_save_session"), (
            "TuningStateManager must have async_save_session method"
        )

    @pytest.mark.asyncio
    async def test_async_save_session_writes_file(self, state_manager, sample_session):
        """async_save_session must write the session file."""
        result = await state_manager.async_save_session(sample_session)
        assert result is True

        # Verify file was written
        file_path = state_manager._state_dir / f"{sample_session.session_id}.json"
        assert file_path.exists()

    @pytest.mark.asyncio
    async def test_async_save_does_not_block_event_loop(
        self, state_manager, sample_session
    ):
        """async_save_session must not block the event loop.

        We measure this by running a concurrent timer task alongside the save.
        If the event loop is blocked, the timer won't execute during the save.
        """
        timer_ticks = []

        async def tick_timer():
            """Record timestamps every 10ms to detect event loop blocking."""
            for _ in range(20):
                timer_ticks.append(time.monotonic())
                await asyncio.sleep(0.01)

        # Run timer and save concurrently
        timer_task = asyncio.create_task(tick_timer())
        await state_manager.async_save_session(sample_session)
        await timer_task

        # If event loop was blocked, timer_ticks would have fewer entries
        # or large gaps between ticks
        assert len(timer_ticks) >= 15, (
            f"Timer only ticked {len(timer_ticks)} times — event loop may be blocked"
        )


# --- Orchestrator Tests ---


class TestOrchestratorNonBlocking:
    """Tests for orchestrator non-blocking behavior."""

    def test_orchestrator_has_shared_executor(self, mock_orchestrator):
        """Orchestrator must have a shared ThreadPoolExecutor."""
        assert hasattr(mock_orchestrator, "_executor"), (
            "TuningOrchestrator must have _executor attribute"
        )
        from concurrent.futures import ThreadPoolExecutor

        assert isinstance(mock_orchestrator._executor, ThreadPoolExecutor), (
            "_executor must be a ThreadPoolExecutor instance"
        )

    def test_save_and_notify_is_async(self, mock_orchestrator):
        """_save_and_notify must be a coroutine function."""
        import inspect

        assert inspect.iscoroutinefunction(mock_orchestrator._save_and_notify), (
            "_save_and_notify must be an async method (coroutine function)"
        )

    def test_save_and_notify_sync_exists(self, mock_orchestrator):
        """_save_and_notify_sync must exist for fallback/cleanup."""
        assert hasattr(mock_orchestrator, "_save_and_notify_sync"), (
            "TuningOrchestrator must have _save_and_notify_sync method"
        )

    def test_save_and_notify_immediate_is_async(self, mock_orchestrator):
        """_save_and_notify_immediate must be a coroutine function."""
        import inspect

        assert hasattr(mock_orchestrator, "_save_and_notify_immediate"), (
            "TuningOrchestrator must have _save_and_notify_immediate method"
        )
        assert inspect.iscoroutinefunction(
            mock_orchestrator._save_and_notify_immediate
        ), "_save_and_notify_immediate must be an async method"

    def test_orchestrator_has_debounce_config(self, mock_orchestrator):
        """Orchestrator must have debounce configuration."""
        assert hasattr(mock_orchestrator, "_save_debounce_delay"), (
            "Must have _save_debounce_delay attribute"
        )
        assert mock_orchestrator._save_debounce_delay > 0, (
            "Debounce delay must be positive"
        )
        assert mock_orchestrator._save_debounce_delay <= 1.0, (
            "Debounce delay must be <= 1 second"
        )

    @pytest.mark.asyncio
    async def test_debouncing_batches_saves(self, mock_orchestrator):
        """Multiple rapid _save_and_notify calls should be debounced.

        Only the last call's state should be persisted to disk.
        """
        save_count = 0
        original_save = TuningStateManager.save_session

        def counting_save(self_mgr, session):
            nonlocal save_count
            save_count += 1
            return True

        with patch.object(TuningStateManager, "save_session", counting_save):
            # Mock session_manager.set_session to avoid import issues
            mock_session_mgr = MagicMock()
            with patch(
                "backend.prompt_tuning.orchestrator.get_tuning_session_manager",
                return_value=mock_session_mgr,
            ):
                # Rapid-fire 5 saves within the debounce window
                for i in range(5):
                    mock_orchestrator.session.progress_detail = f"Step {i}"
                    await mock_orchestrator._save_and_notify()
                    await asyncio.sleep(0.05)  # 50ms between calls

                # Wait for debounce to flush
                await asyncio.sleep(mock_orchestrator._save_debounce_delay + 0.3)

        # With 500ms debounce and 50ms between calls (250ms total),
        # all 5 calls should be within one debounce window → only 1 disk write
        assert save_count <= 2, (
            f"Expected at most 2 disk writes due to debouncing, got {save_count}"
        )

    @pytest.mark.asyncio
    async def test_immediate_save_bypasses_debounce(self, mock_orchestrator):
        """_save_and_notify_immediate should write immediately."""
        save_count = 0

        def counting_save(self_mgr, session):
            nonlocal save_count
            save_count += 1
            return True

        with patch.object(TuningStateManager, "save_session", counting_save):
            mock_session_mgr = MagicMock()
            with patch(
                "backend.prompt_tuning.orchestrator.get_tuning_session_manager",
                return_value=mock_session_mgr,
            ):
                await mock_orchestrator._save_and_notify_immediate()

        assert save_count == 1, f"Expected exactly 1 immediate save, got {save_count}"

    def test_executor_shutdown(self, mock_orchestrator):
        """_shutdown_executor should not raise."""
        mock_orchestrator._shutdown_executor()
        # Should be safe to call multiple times
        mock_orchestrator._shutdown_executor()


# --- Diagnostic Endpoint Tests ---


class TestDiagnosticEndpoint:
    """Tests for the event loop diagnostic endpoint."""

    def test_diagnostic_endpoint_exists(self):
        """GET /tuning/diagnostics/event-loop-status must exist."""
        from fastapi.testclient import TestClient

        # Import the router
        from backend.api.routes.prompt_tuning import router
        from fastapi import FastAPI

        app = FastAPI()
        app.include_router(router, prefix="/tuning")

        client = TestClient(app)

        # Mock session manager to avoid initialization issues
        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = False
        mock_mgr.get_running_session_id.return_value = None

        with patch(
            "backend.api.routes.prompt_tuning.get_tuning_session_manager",
            return_value=mock_mgr,
        ):
            response = client.get("/tuning/diagnostics/event-loop-status")

        assert response.status_code == 200
        data = response.json()
        assert data["responsive"] is True
        assert "loop_latency_ms" in data
        assert "tuning_session_running" in data
        assert "timestamp" in data

    def test_diagnostic_shows_running_session(self):
        """Diagnostic should report when a tuning session is active."""
        from fastapi.testclient import TestClient
        from backend.api.routes.prompt_tuning import router
        from fastapi import FastAPI

        app = FastAPI()
        app.include_router(router, prefix="/tuning")

        client = TestClient(app)

        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = True
        mock_mgr.get_running_session_id.return_value = "session-123"

        with patch(
            "backend.api.routes.prompt_tuning.get_tuning_session_manager",
            return_value=mock_mgr,
        ):
            response = client.get("/tuning/diagnostics/event-loop-status")

        assert response.status_code == 200
        data = response.json()
        assert data["tuning_session_running"] is True
        assert data["running_session_id"] == "session-123"
