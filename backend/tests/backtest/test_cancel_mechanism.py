"""Tests for backtest cancel mechanism.

This module tests the complete cancel flow including API endpoints,
session state transitions, and integration with backtest_process.
"""

import pytest
import asyncio
import json
from pathlib import Path
from unittest.mock import MagicMock, patch, AsyncMock
from types import SimpleNamespace

from starlette.requests import Request


class TestCancelEndpointIntegration:
    """Test suite for cancel endpoint integration."""

    def _build_request(self, client_ip="127.0.0.1"):
        """Helper to build a mock Request object."""
        scope = {
            "type": "http",
            "http_version": "1.1",
            "method": "POST",
            "path": "/api/backtest/session/cancel",
            "raw_path": b"/api/backtest/session/cancel",
            "query_string": b"",
            "headers": [
                (b"user-agent", b"pytest"),
                (b"referer", b"http://localhost/test"),
            ],
            "client": (client_ip, 50000),
            "server": ("testserver", 80),
            "scheme": "http",
            "root_path": "",
        }
        return Request(scope)


class TestCancelMechanism:
    """Test suite for cancel mechanism."""

    def test_subprocess_cancel_writes_both_flags(self, tmp_path, monkeypatch):
        """Test that subprocess cancel writes both cancel_requested and stop_requested to state file."""
        from api.routes import backtest as backtest_routes

        session = SimpleNamespace(
            process_type="subprocess",
            status=SimpleNamespace(value="running"),
            agent_type="llm",
            cancel_requested=False
        )

        state_file = tmp_path / "session.json"
        state_file.write_text(json.dumps({
            "session_id": "session",
            "agent_type": "llm",
            "status": "running",
            "cancel_requested": False,
            "stop_requested": False
        }), encoding='utf-8')

        class _ManagerStub:
            def get_session(self, session_id):
                return session

            def restore_session_from_file(self, session_id):
                return None

            def cancel_session(self, session_id):
                session.cancel_requested = True
                return True

        class _StateManagerStub:
            def load_raw_state(self, session_id):
                return json.loads(state_file.read_text(encoding='utf-8'))

            def get_state_file_path(self, session_id):
                return state_file

            def _get_state_file_path(self, session_id, agent_type):
                return state_file

        test_helper = TestCancelEndpointIntegration()
        monkeypatch.setattr(backtest_routes, "get_session_manager", lambda: _ManagerStub())
        monkeypatch.setattr(backtest_routes, "get_state_manager", lambda: _StateManagerStub())

        result = asyncio.run(backtest_routes.cancel_backtest("session", test_helper._build_request()))

        # Verify both flags are written to state file
        saved_state = json.loads(state_file.read_text(encoding='utf-8'))
        assert saved_state["stop_requested"] is True
        assert saved_state["cancel_requested"] is True  # Key fix

    def test_thread_cancel_calls_manager_cancel(self, monkeypatch):
        """Test that thread mode calls manager.cancel_session()."""
        from api.routes import backtest as backtest_routes

        session = SimpleNamespace(
            process_type="thread",
            status=SimpleNamespace(value="running"),
            agent_type="llm",
            cancel_requested=False
        )

        cancel_called = {"value": False}

        class _ManagerStub:
            def get_session(self, session_id):
                return session

            def restore_session_from_file(self, session_id):
                return None

            def cancel_session(self, session_id):
                cancel_called["value"] = True
                session.cancel_requested = True
                return True

        test_helper = TestCancelEndpointIntegration()
        monkeypatch.setattr(backtest_routes, "get_session_manager", lambda: _ManagerStub())

        result = asyncio.run(backtest_routes.cancel_backtest("session", test_helper._build_request()))

        assert cancel_called["value"] is True
        assert result["status"] == "cancel_requested"

    def test_cancel_idempotent_when_already_cancelled(self, tmp_path, monkeypatch):
        """Test that canceling an already cancelled session is idempotent."""
        from api.routes import backtest as backtest_routes

        session = SimpleNamespace(
            process_type="subprocess",
            status=SimpleNamespace(value="cancelled"),
            agent_type="llm",
            cancel_requested=True
        )

        state_file = tmp_path / "session.json"
        state_file.write_text(json.dumps({
            "session_id": "session",
            "agent_type": "llm",
            "status": "cancelled",
            "cancel_requested": True,
            "stop_requested": True
        }), encoding='utf-8')

        class _ManagerStub:
            def get_session(self, session_id):
                return session

            def restore_session_from_file(self, session_id):
                return None

        class _StateManagerStub:
            def load_raw_state(self, session_id):
                return json.loads(state_file.read_text(encoding='utf-8'))

        test_helper = TestCancelEndpointIntegration()
        monkeypatch.setattr(backtest_routes, "get_session_manager", lambda: _ManagerStub())
        monkeypatch.setattr(backtest_routes, "get_state_manager", lambda: _StateManagerStub())

        result = asyncio.run(backtest_routes.cancel_backtest("session", test_helper._build_request()))

        # Should return noop for already cancelled session
        assert result["status"] == "noop"
        assert "already" in result["message"].lower()

    def test_cancel_noop_for_completed_session(self, tmp_path, monkeypatch):
        """Test that canceling a completed session returns noop."""
        from api.routes import backtest as backtest_routes

        session = SimpleNamespace(
            process_type="subprocess",
            status=SimpleNamespace(value="completed"),
            agent_type="llm",
            cancel_requested=False
        )

        state_file = tmp_path / "session.json"
        state_file.write_text(json.dumps({
            "session_id": "session",
            "agent_type": "llm",
            "status": "completed",
            "cancel_requested": False,
            "stop_requested": False
        }), encoding='utf-8')

        class _ManagerStub:
            def get_session(self, session_id):
                return session

            def restore_session_from_file(self, session_id):
                return None

        class _StateManagerStub:
            def load_raw_state(self, session_id):
                return json.loads(state_file.read_text(encoding='utf-8'))

        test_helper = TestCancelEndpointIntegration()
        monkeypatch.setattr(backtest_routes, "get_session_manager", lambda: _ManagerStub())
        monkeypatch.setattr(backtest_routes, "get_state_manager", lambda: _StateManagerStub())

        result = asyncio.run(backtest_routes.cancel_backtest("session", test_helper._build_request()))

        # Should return noop for completed session
        assert result["status"] == "noop"
