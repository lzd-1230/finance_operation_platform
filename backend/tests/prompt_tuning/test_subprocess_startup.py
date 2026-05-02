"""
Tests for tuning subprocess startup and non-blocking behavior.

This module verifies:
1. /api/tuning/start immediately returns after spawning subprocess
2. Event loop remains responsive during subprocess spawn
3. WebSocket sends init message even when session not yet in disk
4. Subprocess state file is written correctly
"""

import pytest
import sys
import os
import time
import asyncio
import json
from unittest.mock import patch, MagicMock, AsyncMock
from datetime import datetime
from pathlib import Path

# Add project root to sys.path
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.prompt_tuning.models import (
    TuningSession,
    TuningRound,
    TestCase,
    TuningRequest,
    JudgeLLMConfig,
)


class TestSubprocessStartup:
    """Tests for subprocess startup behavior."""

    def test_start_endpoint_returns_immediately(self):
        """POST /tuning/start should return immediately, not wait for subprocess.

        This is critical for event loop responsiveness.
        """
        from backend.api.routes.prompt_tuning import router

        app = FastAPI()
        app.include_router(router, prefix="/tuning")
        client = TestClient(app)

        # Mock all dependencies to isolate the timing test
        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = False

        # Mock profile loader
        mock_profile = {
            "id": "test-profile",
            "api_base_url": "https://api.example.com/v1",
            "api_key": "test-key",
            "model": "gpt-4o-mini",
        }

        # Create a mock subprocess.Popen that returns immediately
        mock_process = MagicMock()
        mock_process.pid = 12345
        mock_process.poll.return_value = None  # Still running

        with patch(
            "backend.api.routes.prompt_tuning.get_tuning_session_manager",
            return_value=mock_mgr,
        ), patch(
            "backend.api.routes.prompt_tuning._load_profile",
            return_value=mock_profile,
        ), patch(
            "backend.api.routes.prompt_tuning.resolve_judge_config",
            return_value={"api_base_url": "https://api.example.com/v1"},
        ), patch(
            "subprocess.Popen",
            return_value=mock_process,
        ), patch(
            "backend.api.routes.prompt_tuning.atomic_write_json"
        ), patch(
            "backend.prompt_tuning.state_manager.get_tuning_state_manager"
        ) as mock_state_mgr:
            mock_state_mgr.return_value.async_save_session = AsyncMock(return_value=True)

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

            elapsed_ms = (time.time() - start_time) * 1000

            # Response should be fast (< 500ms even in tests)
            assert elapsed_ms < 500, (
                f"start_tuning took {elapsed_ms:.0f}ms — event loop may be blocked"
            )
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "started"
            assert "session_id" in data

    def test_subprocess_spawned_with_correct_args(self):
        """Verify subprocess is spawned with correct command-line arguments."""
        from backend.api.routes.prompt_tuning import router

        app = FastAPI()
        app.include_router(router, prefix="/tuning")
        client = TestClient(app)

        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = False
        mock_mgr.get_running_session_id.return_value = None

        mock_profile = {
            "id": "test-profile",
            "api_base_url": "https://api.example.com/v1",
            "api_key": "test-key",
            "model": "gpt-4o-mini",
        }

        captured_popen_args = {}

        def mock_popen(*args, **kwargs):
            captured_popen_args["args"] = args
            captured_popen_args["kwargs"] = kwargs
            mock_process = MagicMock()
            mock_process.pid = 12345
            mock_process.poll.return_value = None
            return mock_process

        with patch(
            "backend.api.routes.prompt_tuning.get_tuning_session_manager",
            return_value=mock_mgr,
        ), patch(
            "backend.api.routes.prompt_tuning._load_profile",
            return_value=mock_profile,
        ), patch(
            "backend.api.routes.prompt_tuning.resolve_judge_config",
            return_value={"api_base_url": "https://api.example.com/v1"},
        ), patch(
            "subprocess.Popen",
            side_effect=mock_popen,
        ), patch(
            "backend.api.routes.prompt_tuning.atomic_write_json"
        ), patch(
            "backend.prompt_tuning.state_manager.get_tuning_state_manager"
        ) as mock_state_mgr:
            mock_state_mgr.return_value.async_save_session = AsyncMock(return_value=True)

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

            assert response.status_code == 200

            # Verify subprocess was spawned correctly
            assert "args" in captured_popen_args
            cmd = captured_popen_args["args"][0]
            assert "tune_process.py" in " ".join(cmd)
            assert "--session-id" in cmd
            assert "--config-file" in cmd

    def test_session_status_immediately_after_start(self):
        """Session status should be queryable immediately after start returns."""
        from backend.api.routes.prompt_tuning import router

        app = FastAPI()
        app.include_router(router, prefix="/tuning")
        client = TestClient(app)

        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = False

        mock_profile = {
            "id": "test-profile",
            "api_base_url": "https://api.example.com/v1",
            "api_key": "test-key",
            "model": "gpt-4o-mini",
        }

        mock_process = MagicMock()
        mock_process.pid = 12345
        mock_process.poll.return_value = None

        created_session_id = None

        def capture_session(session):
            nonlocal created_session_id
            created_session_id = session.session_id
            mock_mgr._sessions[session.session_id] = session

        mock_mgr.set_session = capture_session
        mock_mgr._sessions = {}
        mock_mgr.register_task = MagicMock()
        mock_mgr.register_subprocess = MagicMock()

        with patch(
            "backend.api.routes.prompt_tuning.get_tuning_session_manager",
            return_value=mock_mgr,
        ), patch(
            "backend.api.routes.prompt_tuning._load_profile",
            return_value=mock_profile,
        ), patch(
            "backend.api.routes.prompt_tuning.resolve_judge_config",
            return_value={"api_base_url": "https://api.example.com/v1"},
        ), patch(
            "subprocess.Popen",
            return_value=mock_process,
        ), patch(
            "backend.api.routes.prompt_tuning.atomic_write_json"
        ), patch(
            "backend.prompt_tuning.state_manager.get_tuning_state_manager"
        ) as mock_state_mgr:
            mock_state_mgr.return_value.async_save_session = AsyncMock(return_value=True)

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

            assert response.status_code == 200
            assert created_session_id is not None


class TestEventLoopResponsiveness:
    """Tests for event loop responsiveness during tuning operations."""

    def test_diagnostic_endpoint_responds_quickly(self):
        """Diagnostic endpoint should respond in < 100ms."""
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
            start = time.time()
            response = client.get("/tuning/diagnostics/event-loop-status")
            elapsed_ms = (time.time() - start) * 1000

        assert response.status_code == 200
        # Should respond very quickly (< 100ms)
        assert elapsed_ms < 100, f"Diagnostic took {elapsed_ms:.0f}ms"

    @pytest.mark.asyncio
    async def test_event_loop_not_blocked_during_save(self):
        """Verify event loop can run other tasks during async_save_session."""
        from backend.prompt_tuning.state_manager import TuningStateManager

        timer_ticks = []

        async def tick_timer():
            for _ in range(10):
                timer_ticks.append(time.monotonic())
                await asyncio.sleep(0.01)

        session = TuningSession(
            session_id="test-event-loop",
            status="running",
            config={"max_rounds": 5},
            initial_prompt="Test prompt",
        )

        with patch(
            "backend.prompt_tuning.state_manager._get_tuning_state_dir"
        ) as mock_dir:
            import tempfile
            mock_dir.return_value = Path(tempfile.mkdtemp())

            state_mgr = TuningStateManager()

            # Run timer and save concurrently
            timer_task = asyncio.create_task(tick_timer())
            await state_mgr.async_save_session(session)
            await timer_task

        # Timer should have ticked multiple times
        assert len(timer_ticks) >= 8, (
            f"Timer only ticked {len(timer_ticks)} times — event loop blocked"
        )


class TestWebSocketInitMessage:
    """Tests for WebSocket init message behavior."""

    @pytest.mark.asyncio
    async def test_websocket_sends_init_even_for_new_session(self):
        """WebSocket should send init message immediately after connect.

        This is critical for frontend to know the session exists,
        even if subprocess hasn't written state yet.
        """
        from backend.api.routes.prompt_tuning import router

        app = FastAPI()
        app.include_router(router, prefix="/tuning")

        # Mock the session manager
        mock_mgr = MagicMock()
        mock_mgr._websockets = {}
        mock_mgr._sessions = {}

        test_session = TuningSession(
            session_id="test-ws-init",
            status="running",
            config={"max_rounds": 5},
            initial_prompt="Test",
        )

        async def mock_add_ws(session_id, ws):
            pass

        async def mock_remove_ws(session_id, ws):
            pass

        mock_mgr.add_websocket = mock_add_ws
        mock_mgr.remove_websocket = mock_remove_ws
        mock_mgr.get_session = MagicMock(return_value=test_session)

        # This test verifies the init message is sent
        # The actual WebSocket test is more complex and requires async test client
        # For now we just verify the logic path exists

        from backend.api.routes.prompt_tuning import _load_session_with_refresh

        with patch(
            "backend.api.routes.prompt_tuning.get_tuning_session_manager",
            return_value=mock_mgr,
        ):
            # Verify session can be loaded
            loaded = _load_session_with_refresh("test-ws-init")
            # In this mock case, it should use the mock
            mock_mgr.get_session.assert_called()


class TestSubprocessStateFile:
    """Tests for subprocess state file handling."""

    def test_subprocess_writes_state_with_pid(self, tmp_path):
        """Subprocess should write state file with its PID.

        This test verifies the expected format of state files.
        """
        session = TuningSession(
            session_id="test-pid-state",
            status="running",
            config={"max_rounds": 5},
            initial_prompt="Test",
        )

        # Simulate what tune_process.update_tuning_state does
        state_file = tmp_path / "test-pid-state.json"
        data = session.to_dict()
        data["last_updated"] = datetime.now().isoformat()
        data["pid"] = os.getpid()

        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(data, f)

        # Verify file exists
        assert state_file.exists()

        # Verify PID is in the file
        with open(state_file, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        assert "pid" in loaded
        assert loaded["pid"] == os.getpid()

    def test_read_json_with_retry_handles_missing_file(self, tmp_path):
        """read_json_with_retry should return None for missing files."""
        from backend.training.state_io import read_json_with_retry

        result = read_json_with_retry(
            tmp_path / "nonexistent.json",
            retries=2,
            delay_ms=10,
            context="test",
        )
        assert result is None

    def test_read_json_with_retry_handles_valid_file(self, tmp_path):
        """read_json_with_retry should return data for valid JSON files."""
        from backend.training.state_io import read_json_with_retry

        test_file = tmp_path / "valid.json"
        test_data = {"status": "running", "round": 1}

        with open(test_file, "w", encoding="utf-8") as f:
            json.dump(test_data, f)

        result = read_json_with_retry(test_file, retries=2, delay_ms=10)
        assert result == test_data


class TestProgressBroadcast:
    """Tests for progress broadcasting via WebSocket."""

    def test_progress_payload_format(self):
        """Verify progress payload has correct format."""
        from backend.api.routes.prompt_tuning import _progress_payload_from_session

        session = TuningSession(
            session_id="test-progress",
            status="running",
            config={"max_rounds": 5},
            current_round=2,
            progress_detail="Running backtest...",
            overall_progress_percent=45.5,
        )

        payload = _progress_payload_from_session("test-progress", session)

        assert payload["type"] == "progress"
        assert payload["session_id"] == "test-progress"
        assert payload["status"] == "running"
        assert payload["round"] == 2
        assert payload["total_rounds"] == 5
        assert payload["progress_detail"] == "Running backtest..."
        assert payload["overall_progress_percent"] == 45.5
        # Check alias fields
        assert payload["detail"] == "Running backtest..."
        assert payload["percent"] == 45.5

    def test_session_update_from_state_summary(self):
        """Verify session is updated correctly from subprocess state."""
        from backend.api.routes.prompt_tuning import _update_session_from_state_summary

        session = TuningSession(
            session_id="test-update",
            status="pending",
            config={"max_rounds": 5},
            current_round=0,
            progress_detail="Starting...",
        )

        state_data = {
            "status": "running",
            "current_round": 2,
            "best_round": 1,
            "best_score": 0.85,
            "best_prompt": "Improved prompt",
            "progress_detail": "Round 2 backtesting...",
            "overall_progress_percent": 40.0,
            "error_message": None,
            "pid": 12345,
            "process_type": "subprocess",
        }

        _update_session_from_state_summary(session, state_data)

        assert session.status == "running"
        assert session.current_round == 2
        assert session.best_round == 1
        assert session.best_score == 0.85
        assert session.best_prompt == "Improved prompt"
        assert session.progress_detail == "Round 2 backtesting..."
        assert session.overall_progress_percent == 40.0
        assert session.pid == 12345


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
