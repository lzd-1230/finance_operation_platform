"""
WebSocket tests for Prompt Tuning.

Tests cover WebSocket connection management and message broadcasting.
"""

import pytest
import sys
import os
import asyncio
from unittest.mock import patch, MagicMock, AsyncMock
from datetime import datetime

# Add project root to sys.path (go up 4 levels from test file)
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from fastapi.testclient import TestClient
from fastapi import FastAPI, WebSocket
from fastapi.websockets import WebSocketDisconnect

# Import models and session manager
from backend.prompt_tuning.models import TuningSession, TuningRound, BacktestCaseResult
from backend.prompt_tuning.session_manager import TuningSessionManager


class TestTuningSessionManager:
    """Tests for TuningSessionManager WebSocket management."""

    @pytest.mark.asyncio
    async def test_add_websocket(self):
        """Test adding a WebSocket connection."""
        mgr = TuningSessionManager()

        # Mock WebSocket
        mock_ws = MagicMock(spec=WebSocket)
        mock_ws.send_json = AsyncMock()

        await mgr.add_websocket("session-1", mock_ws)

        assert "session-1" in mgr._websockets
        assert mock_ws in mgr._websockets["session-1"]

    @pytest.mark.asyncio
    async def test_remove_websocket(self):
        """Test removing a WebSocket connection."""
        mgr = TuningSessionManager()

        mock_ws = MagicMock(spec=WebSocket)
        mgr._websockets["session-1"] = [mock_ws]

        await mgr.remove_websocket("session-1", mock_ws)

        assert mock_ws not in mgr._websockets.get("session-1", [])

    @pytest.mark.asyncio
    async def test_broadcast_message(self):
        """Test broadcasting message to all WebSockets."""
        mgr = TuningSessionManager()

        # Create multiple mock WebSockets
        mock_ws1 = MagicMock(spec=WebSocket)
        mock_ws1.send_json = AsyncMock()
        mock_ws2 = MagicMock(spec=WebSocket)
        mock_ws2.send_json = AsyncMock()

        mgr._websockets["session-1"] = [mock_ws1, mock_ws2]

        # Broadcast message
        message = {"type": "progress", "percent": 50}
        await mgr.broadcast("session-1", message)

        # Verify both WebSockets received the message
        mock_ws1.send_json.assert_called_once_with(message)
        mock_ws2.send_json.assert_called_once_with(message)

    @pytest.mark.asyncio
    async def test_broadcast_dead_websocket(self):
        """Test broadcasting handles dead WebSockets gracefully."""
        mgr = TuningSessionManager()

        # Create one working and one dead WebSocket
        mock_ws_alive = MagicMock(spec=WebSocket)
        mock_ws_alive.send_json = AsyncMock()

        mock_ws_dead = MagicMock(spec=WebSocket)
        mock_ws_dead.send_json = AsyncMock(side_effect=Exception("Connection closed"))

        mgr._websockets["session-1"] = [mock_ws_alive, mock_ws_dead]

        # Broadcast message - dead WebSocket should be removed
        message = {"type": "progress", "percent": 50}
        await mgr.broadcast("session-1", message)

        # Alive WebSocket received message
        mock_ws_alive.send_json.assert_called_once_with(message)

        # Dead WebSocket should be removed from list
        assert mock_ws_dead not in mgr._websockets["session-1"]

    @pytest.mark.asyncio
    async def test_broadcast_no_websockets(self):
        """Test broadcasting when no WebSockets are connected."""
        mgr = TuningSessionManager()

        # Should not raise error
        message = {"type": "progress", "percent": 50}
        await mgr.broadcast("session-1", message)

        assert "session-1" not in mgr._websockets

    @pytest.mark.asyncio
    async def test_broadcast_multiple_sessions(self):
        """Test broadcasting to different sessions doesn't interfere."""
        mgr = TuningSessionManager()

        # Create WebSockets for different sessions
        mock_ws1 = MagicMock(spec=WebSocket)
        mock_ws1.send_json = AsyncMock()
        mock_ws2 = MagicMock(spec=WebSocket)
        mock_ws2.send_json = AsyncMock()

        await mgr.add_websocket("session-1", mock_ws1)
        await mgr.add_websocket("session-2", mock_ws2)

        # Broadcast to session-1 only
        message1 = {"type": "progress", "session": "session-1"}
        await mgr.broadcast("session-1", message1)

        # Only session-1 WebSocket should receive message
        mock_ws1.send_json.assert_called_once()
        mock_ws2.send_json.assert_not_called()


class TestWebSocketEndpoint:
    """Tests for WebSocket endpoint."""

    @pytest.fixture
    def app(self):
        """Create test app with WebSocket route."""
        app = FastAPI()
        from backend.api.routes import prompt_tuning
        app.include_router(prompt_tuning.router, prefix="/api/tuning")
        return app

    @pytest.fixture
    def mock_session(self):
        """Create mock tuning session."""
        return TuningSession(
            session_id="ws-test-session",
            status="pending",
            config={"max_rounds": 3},
            rounds=[],
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat(),
        )

    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    def test_websocket_connect_and_receive_init(
        self, mock_get_mgr, app, mock_session
    ):
        """Test WebSocket connection receives init message."""
        mock_mgr = MagicMock()
        mock_mgr.get_session.return_value = mock_session
        mock_mgr.add_websocket = AsyncMock()
        mock_mgr.remove_websocket = AsyncMock()
        mock_get_mgr.return_value = mock_mgr

        client = TestClient(app)

        # Connect to WebSocket
        with client.websocket_connect("/api/tuning/ws/ws-test-session") as websocket:
            data = websocket.receive_json()
            assert data["type"] == "init"
            assert data["session"]["session_id"] == "ws-test-session"

    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    def test_websocket_disconnect_handled(
        self, mock_get_mgr, app, mock_session
    ):
        """Test WebSocket disconnect is handled gracefully."""
        mock_mgr = MagicMock()
        mock_mgr.get_session.return_value = mock_session
        mock_mgr.add_websocket = AsyncMock()
        mock_mgr.remove_websocket = AsyncMock()
        mock_get_mgr.return_value = mock_mgr

        client = TestClient(app)

        # Connect and disconnect
        with client.websocket_connect("/api/tuning/ws/ws-test-session") as websocket:
            # Receive init message
            websocket.receive_json()
            # Connection closes on exit

        # Verify remove_websocket was called
        mock_mgr.remove_websocket.assert_called_once()

    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    def test_websocket_non_existent_session(
        self, mock_get_mgr, app
    ):
        """Test WebSocket connection to non-existent session."""
        mock_mgr = MagicMock()
        mock_mgr.get_session.return_value = None
        mock_mgr.add_websocket = AsyncMock()
        mock_mgr.remove_websocket = AsyncMock()
        mock_get_mgr.return_value = mock_mgr

        client = TestClient(app)

        # Should still connect, but no init message with session data
        with client.websocket_connect("/api/tuning/ws/non-existent") as websocket:
            # May receive init with None session or no message
            # Connection should not raise error
            pass


class TestProgressMessages:
    """Tests for progress message broadcasting."""

    @pytest.mark.asyncio
    async def test_round_complete_message(self):
        """Test broadcasting round complete message."""
        mgr = TuningSessionManager()

        mock_ws = MagicMock(spec=WebSocket)
        mock_ws.send_json = AsyncMock()
        await mgr.add_websocket("session-1", mock_ws)

        message = {
            "type": "round_complete",
            "round": 0,
            "avg_score": 0.75,
            "avg_excess_return": 0.05,
            "avg_absolute_return": 0.10,
            "avg_max_drawdown": -0.15,
            "results": [],
        }

        await mgr.broadcast("session-1", message)

        mock_ws.send_json.assert_called_once_with(message)

    @pytest.mark.asyncio
    async def test_judge_result_message(self):
        """Test broadcasting judge result message."""
        mgr = TuningSessionManager()

        mock_ws = MagicMock(spec=WebSocket)
        mock_ws.send_json = AsyncMock()
        await mgr.add_websocket("session-1", mock_ws)

        message = {
            "type": "judge_result",
            "round": 0,
            "analysis": "Performance improved",
            "score_improvement": 0.05,
            "new_prompt_length": 500,
        }

        await mgr.broadcast("session-1", message)

        mock_ws.send_json.assert_called_once_with(message)

    @pytest.mark.asyncio
    async def test_error_message(self):
        """Test broadcasting error message."""
        mgr = TuningSessionManager()

        mock_ws = MagicMock(spec=WebSocket)
        mock_ws.send_json = AsyncMock()
        await mgr.add_websocket("session-1", mock_ws)

        message = {
            "type": "error",
            "message": "Judge LLM failed",
        }

        await mgr.broadcast("session-1", message)

        mock_ws.send_json.assert_called_once_with(message)

    @pytest.mark.asyncio
    async def test_completed_message(self):
        """Test broadcasting session completed message."""
        mgr = TuningSessionManager()

        mock_ws = MagicMock(spec=WebSocket)
        mock_ws.send_json = AsyncMock()
        await mgr.add_websocket("session-1", mock_ws)

        message = {
            "type": "completed",
            "best_round": 2,
            "best_score": 0.85,
            "best_prompt": "Optimized prompt",
        }

        await mgr.broadcast("session-1", message)

        mock_ws.send_json.assert_called_once_with(message)

    @pytest.mark.asyncio
    async def test_progress_update_message(self):
        """Test broadcasting progress update message."""
        mgr = TuningSessionManager()

        mock_ws = MagicMock(spec=WebSocket)
        mock_ws.send_json = AsyncMock()
        await mgr.add_websocket("session-1", mock_ws)

        message = {
            "type": "progress",
            "round": 0,
            "phase": "backtest",
            "case_index": 1,
            "total_cases": 3,
            "detail": "Running backtest for stock 600019",
            "percent": 25.0,
        }

        await mgr.broadcast("session-1", message)

        mock_ws.send_json.assert_called_once_with(message)

    @pytest.mark.asyncio
    async def test_judging_message(self):
        """Test broadcasting judging message."""
        mgr = TuningSessionManager()

        mock_ws = MagicMock(spec=WebSocket)
        mock_ws.send_json = AsyncMock()
        await mgr.add_websocket("session-1", mock_ws)

        message = {
            "type": "judging",
            "round": 1,
        }

        await mgr.broadcast("session-1", message)

        mock_ws.send_json.assert_called_once_with(message)

    @pytest.mark.asyncio
    async def test_round_detail_message(self):
        """Test broadcasting round detail message (verbose mode)."""
        mgr = TuningSessionManager()

        mock_ws = MagicMock(spec=WebSocket)
        mock_ws.send_json = AsyncMock()
        await mgr.add_websocket("session-1", mock_ws)

        message = {
            "type": "round_detail",
            "round": 0,
            "current_prompt": "You are a trader",
            "current_prompt_length": 16,
            "current_prompt_preview": "You are a trader",
            "backtest_results": [],
            "avg_score": 0.75,
            "avg_excess_return": 0.05,
            "avg_absolute_return": 0.10,
            "avg_max_drawdown": -0.15,
            "judge_analysis": "Good performance",
            "new_prompt": "Optimized prompt",
            "new_prompt_length": 16,
            "is_best": True,
            "round_comparison": {},
        }

        await mgr.broadcast("session-1", message)

        mock_ws.send_json.assert_called_once_with(message)
        # Verify message structure
        call_args = mock_ws.send_json.call_args[0][0]
        assert call_args["type"] == "round_detail"
        assert "current_prompt" in call_args
        assert "backtest_results" in call_args


class TestWebSocketConcurrency:
    """Tests for concurrent WebSocket operations."""

    @pytest.mark.asyncio
    async def test_concurrent_broadcasts(self):
        """Test handling multiple concurrent broadcasts."""
        mgr = TuningSessionManager()

        # Create multiple WebSockets
        websockets = []
        for i in range(3):
            mock_ws = MagicMock(spec=WebSocket)
            mock_ws.send_json = AsyncMock()
            websockets.append(mock_ws)
            await mgr.add_websocket("session-1", mock_ws)

        # Send multiple messages concurrently
        messages = [
            {"type": "progress", "percent": 25},
            {"type": "progress", "percent": 50},
            {"type": "progress", "percent": 75},
        ]

        tasks = [mgr.broadcast("session-1", msg) for msg in messages]
        await asyncio.gather(*tasks)

        # Each WebSocket should receive all messages
        for ws in websockets:
            assert ws.send_json.call_count == 3

    @pytest.mark.asyncio
    async def test_add_remove_while_broadcasting(self):
        """Test adding/removing WebSocket while broadcasting."""
        mgr = TuningSessionManager()

        mock_ws1 = MagicMock(spec=WebSocket)
        mock_ws1.send_json = AsyncMock()
        await mgr.add_websocket("session-1", mock_ws1)

        # First broadcast
        await mgr.broadcast("session-1", {"type": "progress", "percent": 25})
        assert mock_ws1.send_json.call_count == 1

        # Add second WebSocket
        mock_ws2 = MagicMock(spec=WebSocket)
        mock_ws2.send_json = AsyncMock()
        await mgr.add_websocket("session-1", mock_ws2)

        # Second broadcast - both should receive
        await mgr.broadcast("session-1", {"type": "progress", "percent": 50})
        assert mock_ws1.send_json.call_count == 2
        assert mock_ws2.send_json.call_count == 1

        # Remove first WebSocket
        await mgr.remove_websocket("session-1", mock_ws1)

        # Third broadcast - only second should receive
        await mgr.broadcast("session-1", {"type": "progress", "percent": 75})
        assert mock_ws1.send_json.call_count == 2  # No new message
        assert mock_ws2.send_json.call_count == 2  # Received new message


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
