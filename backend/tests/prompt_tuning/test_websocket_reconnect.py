"""
Tests for WebSocket reconnection logic.

Tests cover:
- Connection recovery after disconnect
- State resync on reconnection
- Multiple reconnection attempts
- Reconnection with active session
"""

import pytest
import sys
import os
import asyncio
from unittest.mock import patch, MagicMock, AsyncMock
from datetime import datetime

# Add project root to sys.path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from fastapi.testclient import TestClient
from fastapi import FastAPI, WebSocket

from backend.prompt_tuning.models import TuningSession, TuningRound
from backend.prompt_tuning.session_manager import TuningSessionManager


class TestWebSocketReconnection:
    """Tests for WebSocket reconnection behavior."""

    @pytest.mark.asyncio
    async def test_reconnect_to_same_session(self):
        """Test reconnecting to the same session."""
        mgr = TuningSessionManager()

        # Create a session
        session = TuningSession(
            session_id="reconnect-test",
            status="running",
            config={"max_rounds": 3},
            current_round=1,
            progress_detail="第1轮回测中...",
            overall_progress_percent=33.3,
        )
        mgr.set_session(session)

        # First connection
        mock_ws1 = MagicMock(spec=WebSocket)
        mock_ws1.send_json = AsyncMock()
        await mgr.add_websocket("reconnect-test", mock_ws1)

        assert "reconnect-test" in mgr._websockets
        assert len(mgr._websockets["reconnect-test"]) == 1

        # Simulate disconnect (remove first websocket)
        await mgr.remove_websocket("reconnect-test", mock_ws1)
        assert mock_ws1 not in mgr._websockets.get("reconnect-test", [])

        # Reconnect with new websocket
        mock_ws2 = MagicMock(spec=WebSocket)
        mock_ws2.send_json = AsyncMock()
        await mgr.add_websocket("reconnect-test", mock_ws2)

        # Session should still exist
        reconnected_session = mgr.get_session("reconnect-test")
        assert reconnected_session is not None
        assert reconnected_session.session_id == "reconnect-test"
        assert reconnected_session.current_round == 1

    @pytest.mark.asyncio
    async def test_reconnect_receives_current_state(self):
        """Test reconnection receives current session state."""
        mgr = TuningSessionManager()

        # Create session in progress
        session = TuningSession(
            session_id="state-test",
            status="running",
            current_round=2,
            best_round=1,
            best_score=0.85,
            rounds=[
                TuningRound(
                    round_number=0,
                    status="completed",
                    backtest_results=[],
                    avg_composite_score=0.75,
                ),
                TuningRound(
                    round_number=1,
                    status="completed",
                    backtest_results=[],
                    avg_composite_score=0.85,
                ),
            ],
            progress_detail="第2轮judging...",
            overall_progress_percent=60.0,
        )
        mgr.set_session(session)

        # Disconnect and reconnect
        mock_ws_old = MagicMock(spec=WebSocket)
        await mgr.add_websocket("state-test", mock_ws_old)
        await mgr.remove_websocket("state-test", mock_ws_old)

        mock_ws_new = MagicMock(spec=WebSocket)
        mock_ws_new.send_json = AsyncMock()
        await mgr.add_websocket("state-test", mock_ws_new)

        # Send current state
        current_session = mgr.get_session("state-test")
        state_message = {
            "type": "init",
            "session_id": current_session.session_id,
            "session": current_session.to_dict(),
        }
        await mgr.broadcast("state-test", state_message)

        # Verify new websocket received current state
        mock_ws_new.send_json.assert_called()
        call_args = mock_ws_new.send_json.call_args[0][0]
        assert call_args["type"] == "init"
        assert call_args["session"]["current_round"] == 2
        assert call_args["session"]["best_round"] == 1

    @pytest.mark.asyncio
    async def test_multiple_reconnections(self):
        """Test multiple reconnection cycles."""
        mgr = TuningSessionManager()

        session = TuningSession(
            session_id="multi-reconnect",
            status="running",
            config={},
        )
        mgr.set_session(session)

        # First connection
        mock_ws1 = MagicMock(spec=WebSocket)
        mock_ws1.send_json = AsyncMock()
        await mgr.add_websocket("multi-reconnect", mock_ws1)
        await mgr.remove_websocket("multi-reconnect", mock_ws1)

        # Second connection
        mock_ws2 = MagicMock(spec=WebSocket)
        mock_ws2.send_json = AsyncMock()
        await mgr.add_websocket("multi-reconnect", mock_ws2)
        await mgr.remove_websocket("multi-reconnect", mock_ws2)

        # Third connection
        mock_ws3 = MagicMock(spec=WebSocket)
        mock_ws3.send_json = AsyncMock()
        await mgr.add_websocket("multi-reconnect", mock_ws3)

        # Session should persist across reconnections
        assert mgr.get_session("multi-reconnect") is not None
        assert len(mgr._websockets["multi-reconnect"]) == 1

    @pytest.mark.asyncio
    async def test_reconnect_after_session_completes(self):
        """Test reconnecting after session has completed."""
        mgr = TuningSessionManager()

        # Create completed session
        session = TuningSession(
            session_id="completed-session",
            status="completed",
            current_round=5,
            best_round=3,
            best_score=0.92,
            rounds=[],
            created_at=datetime.now().isoformat(),
        )
        mgr.set_session(session)

        # Disconnect
        mock_ws1 = MagicMock(spec=WebSocket)
        await mgr.add_websocket("completed-session", mock_ws1)
        await mgr.remove_websocket("completed-session", mock_ws1)

        # Reconnect
        mock_ws2 = MagicMock(spec=WebSocket)
        mock_ws2.send_json = AsyncMock()
        await mgr.add_websocket("completed-session", mock_ws2)

        # Should receive completed state
        reconnected = mgr.get_session("completed-session")
        assert reconnected.status == "completed"
        assert reconnected.best_round == 3

    @pytest.mark.asyncio
    async def test_reconnect_to_nonexistent_session(self):
        """Test reconnecting to non-existent session creates empty state."""
        mgr = TuningSessionManager()

        # Try to get non-existent session
        session = mgr.get_session("non-existent")
        assert session is None

        # Adding websocket to non-existent session should still work
        # (frontend handles this case)
        mock_ws = MagicMock(spec=WebSocket)
        mock_ws.send_json = AsyncMock()
        await mgr.add_websocket("non-existent", mock_ws)

        # WebSocket list exists
        assert "non-existent" in mgr._websockets


class TestWebSocketRecovery:
    """Tests for WebSocket error recovery."""

    @pytest.mark.asyncio
    async def test_broadcast_error_clears_dead_websocket(self):
        """Test that broadcast errors clear dead websockets."""
        mgr = TuningSessionManager()

        session = TuningSession(
            session_id="error-recovery",
            status="running",
            config={},
        )
        mgr.set_session(session)

        # Add working websocket
        mock_ws_alive = MagicMock(spec=WebSocket)
        mock_ws_alive.send_json = AsyncMock()
        await mgr.add_websocket("error-recovery", mock_ws_alive)

        # Add dead websocket
        mock_ws_dead = MagicMock(spec=WebSocket)
        mock_ws_dead.send_json = AsyncMock(side_effect=Exception("Connection closed"))
        await mgr.add_websocket("error-recovery", mock_ws_dead)

        # Broadcast - dead websocket should be removed
        await mgr.broadcast("error-recovery", {"type": "test"})

        # Only alive websocket should remain
        assert mock_ws_alive in mgr._websockets["error-recovery"]
        assert mock_ws_dead not in mgr._websockets.get("error-recovery", [])

    @pytest.mark.asyncio
    async def test_reconnect_after_broadcast_failure(self):
        """Test reconnecting after broadcast failure."""
        mgr = TuningSessionManager()

        session = TuningSession(
            session_id="broadcast-fail",
            status="running",
            config={},
        )
        mgr.set_session(session)

        # First websocket fails on send
        mock_ws1 = MagicMock(spec=WebSocket)
        mock_ws1.send_json = AsyncMock(side_effect=Exception("Send failed"))
        await mgr.add_websocket("broadcast-fail", mock_ws1)

        # Broadcast clears the failed websocket
        await mgr.broadcast("broadcast-fail", {"type": "test"})

        # Reconnect with new websocket
        mock_ws2 = MagicMock(spec=WebSocket)
        mock_ws2.send_json = AsyncMock()
        await mgr.add_websocket("broadcast-fail", mock_ws2)

        # New websocket should work
        await mgr.broadcast("broadcast-fail", {"type": "test2"})
        mock_ws2.send_json.assert_called()

    @pytest.mark.asyncio
    async def test_multiple_simultaneous_reconnections(self):
        """Test handling multiple clients reconnecting simultaneously."""
        mgr = TuningSessionManager()

        session = TuningSession(
            session_id="simultaneous-reconnect",
            status="running",
            config={},
        )
        mgr.set_session(session)

        # Multiple clients reconnect
        reconnect_tasks = []
        for i in range(3):
            async def reconnect(i=i):
                mock_ws = MagicMock(spec=WebSocket)
                mock_ws.send_json = AsyncMock()
                await mgr.add_websocket("simultaneous-reconnect", mock_ws)
                return mock_ws

            reconnect_tasks.append(reconnect())

        websockets = await asyncio.gather(*reconnect_tasks)

        # All websockets should be connected
        assert len(mgr._websockets["simultaneous-reconnect"]) == 3

        # Broadcast should reach all
        await mgr.broadcast("simultaneous-reconnect", {"type": "test"})
        for ws in websockets:
            ws.send_json.assert_called()


class TestWebSocketSessionPersistence:
    """Tests for session state persistence across reconnections."""

    @pytest.mark.asyncio
    async def test_session_state_persists_across_reconnect(self):
        """Test session state persists when websocket reconnects."""
        mgr = TuningSessionManager()

        # Create session with specific state
        session = TuningSession(
            session_id="persist-test",
            status="running",
            current_round=2,
            best_round=1,
            best_score=0.88,
            best_prompt="Optimized prompt v1",
            rounds=[],
        )
        mgr.set_session(session)

        # Disconnect and reconnect
        mock_ws1 = MagicMock(spec=WebSocket)
        await mgr.add_websocket("persist-test", mock_ws1)
        await mgr.remove_websocket("persist-test", mock_ws1)

        mock_ws2 = MagicMock(spec=WebSocket)
        await mgr.add_websocket("persist-test", mock_ws2)

        # Session state should be unchanged
        reconnected = mgr.get_session("persist-test")
        assert reconnected.current_round == 2
        assert reconnected.best_score == 0.88
        assert reconnected.best_prompt == "Optimized prompt v1"

    @pytest.mark.asyncio
    async def test_session_updates_visible_on_reconnect(self):
        """Test session updates made during disconnect visible on reconnect."""
        mgr = TuningSessionManager()

        session = TuningSession(
            session_id="update-test",
            status="running",
            current_round=0,
            best_score=0.7,
        )
        mgr.set_session(session)

        # Disconnect
        mock_ws1 = MagicMock(spec=WebSocket)
        await mgr.add_websocket("update-test", mock_ws1)
        await mgr.remove_websocket("update-test", mock_ws1)

        # Update session while disconnected
        session.current_round = 1
        session.best_score = 0.85
        session.rounds.append(
            TuningRound(
                round_number=0,
                status="completed",
                backtest_results=[],
                avg_composite_score=0.75,
            )
        )
        mgr.set_session(session)

        # Reconnect
        mock_ws2 = MagicMock(spec=WebSocket)
        mock_ws2.send_json = AsyncMock()
        await mgr.add_websocket("update-test", mock_ws2)

        # Should see updated state
        reconnected = mgr.get_session("update-test")
        assert reconnected.current_round == 1
        assert reconnected.best_score == 0.85
        assert len(reconnected.rounds) == 1


class TestWebSocketEndpointReconnection:
    """Tests for WebSocket endpoint reconnection handling."""

    @pytest.fixture
    def app(self):
        """Create test app with WebSocket route."""
        app = FastAPI()
        from backend.api.routes import prompt_tuning
        app.include_router(prompt_tuning.router, prefix="/api/tuning")
        return app

    @pytest.fixture
    def mock_session(self):
        """Create mock session."""
        return TuningSession(
            session_id="ws-reconnect-test",
            status="running",
            current_round=1,
            progress_detail="Testing reconnection",
            overall_progress_percent=50.0,
            config={"max_rounds": 3},
            created_at=datetime.now().isoformat(),
        )

    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    def test_websocket_receives_init_on_reconnect(
        self, mock_get_mgr, app, mock_session
    ):
        """Test WebSocket receives init message on connection."""
        mock_mgr = MagicMock()
        mock_mgr.get_session.return_value = mock_session
        mock_mgr.add_websocket = AsyncMock()
        mock_mgr.remove_websocket = AsyncMock()
        mock_get_mgr.return_value = mock_mgr

        client = TestClient(app)

        # First connection
        with client.websocket_connect("/api/tuning/ws/ws-reconnect-test") as ws:
            data = ws.receive_json()
            assert data["type"] == "init"
            assert data["session"]["session_id"] == "ws-reconnect-test"

        # Simulate reconnection (new connection from same client)
        with client.websocket_connect("/api/tuning/ws/ws-reconnect-test") as ws:
            data = ws.receive_json()
            assert data["type"] == "init"
            # Should receive same session state
            assert data["session"]["current_round"] == 1


class TestReconnectionWithActiveOrchestration:
    """Tests for reconnection during active tuning orchestration."""

    @pytest.mark.asyncio
    async def test_reconnect_during_backtest_phase(self):
        """Test reconnecting while backtest is running."""
        mgr = TuningSessionManager()

        # Simulate session in backtest phase
        session = TuningSession(
            session_id="backtest-active",
            status="running",
            current_round=1,
            progress_detail="正在回测 600019...",
            overall_progress_percent=45.0,
        )
        mgr.set_session(session)

        # Initial connection receives state
        mock_ws1 = MagicMock(spec=WebSocket)
        mock_ws1.send_json = AsyncMock()
        await mgr.add_websocket("backtest-active", mock_ws1)

        # Send progress update
        await mgr.broadcast("backtest-active", {
            "type": "progress",
            "round": 1,
            "phase": "backtest",
            "case_index": 1,
            "total_cases": 2,
            "detail": "正在回测 600019...",
        })

        # Disconnect
        await mgr.remove_websocket("backtest-active", mock_ws1)

        # Update progress
        session.progress_detail = "正在回测 601919..."
        session.overall_progress_percent = 55.0
        mgr.set_session(session)

        # Reconnect
        mock_ws2 = MagicMock(spec=WebSocket)
        mock_ws2.send_json = AsyncMock()
        await mgr.add_websocket("backtest-active", mock_ws2)

        # Send new progress update
        await mgr.broadcast("backtest-active", {
            "type": "progress",
            "round": 1,
            "phase": "backtest",
            "case_index": 2,
            "total_cases": 2,
            "detail": "正在回测 601919...",
        })

        # Reconnected client should receive update
        mock_ws2.send_json.assert_called()

    @pytest.mark.asyncio
    async def test_reconnect_during_judging_phase(self):
        """Test reconnecting while judge is running."""
        mgr = TuningSessionManager()

        # Simulate session in judging phase
        session = TuningSession(
            session_id="judging-active",
            status="running",
            current_round=1,
            progress_detail="Judge LLM 分析中...",
            overall_progress_percent=75.0,
        )
        mgr.set_session(session)

        # Disconnect and reconnect
        mock_ws1 = MagicMock(spec=WebSocket)
        await mgr.add_websocket("judging-active", mock_ws1)
        await mgr.remove_websocket("judging-active", mock_ws1)

        mock_ws2 = MagicMock(spec=WebSocket)
        mock_ws2.send_json = AsyncMock()
        await mgr.add_websocket("judging-active", mock_ws2)

        # Send judging completion message
        await mgr.broadcast("judging-active", {
            "type": "judge_result",
            "round": 1,
            "analysis": "Performance improved",
            "score_improvement": 0.05,
            "new_prompt_length": 500,
        })

        # Reconnected client receives judge result
        mock_ws2.send_json.assert_called_once()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
