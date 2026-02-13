"""Tests for cancel_requested and stop_requested flags synchronization.

This module tests that both flags are properly synchronized when a
backtest session is cancelled, ensuring that check_stop_requested()
in backtest_process.py can detect the cancellation request.
"""

import pytest
from unittest.mock import MagicMock, patch
from types import SimpleNamespace

from backtest.session import BacktestSession, BacktestStatus, get_session_manager


class TestCancelFlagsSync:
    """Test suite for cancel/stop flags synchronization."""

    def test_cancel_session_sets_both_flags_running(self):
        """Test that cancel_session sets both flags for RUNNING state."""
        manager = get_session_manager()
        session = BacktestSession(
            session_id="test-s1",
            agent_type="llm",
            status=BacktestStatus.RUNNING
        )
        manager._sessions[session.session_id] = session
        result = manager.cancel_session(session.session_id)
        assert result is True
        assert session.cancel_requested is True
        assert session.stop_requested is True
        # Running session remains RUNNING after cancel (flag signals process to stop)
        assert session.status == BacktestStatus.RUNNING

    def test_cancel_session_sets_both_flags_pending(self):
        """Test that cancel_session sets both flags for PENDING state."""
        manager = get_session_manager()
        session = BacktestSession(
            session_id="test-s2",
            agent_type="llm",
            status=BacktestStatus.PENDING
        )
        manager._sessions[session.session_id] = session
        result = manager.cancel_session(session.session_id)
        assert result is True
        assert session.cancel_requested is True
        assert session.stop_requested is True
        # Pending session becomes CANCELLED immediately
        assert session.status == BacktestStatus.CANCELLED

    def test_cancel_session_idempotent_flags(self):
        """Test that calling cancel_session multiple times has same effect on flags."""
        manager = get_session_manager()
        session = BacktestSession(
            session_id="test-s3",
            agent_type="llm",
            status=BacktestStatus.RUNNING
        )
        manager._sessions[session.session_id] = session
        
        # First cancel
        result1 = manager.cancel_session(session.session_id)
        assert result1 is True
        assert session.cancel_requested is True
        assert session.stop_requested is True
        
        # Second cancel - flags remain True (idempotent)
        result2 = manager.cancel_session(session.session_id)
        # Returns True because status is still RUNNING
        assert result2 is True
        assert session.cancel_requested is True
        assert session.stop_requested is True

    def test_cancel_session_noop_for_completed(self):
        """Test that cancel_session has no effect on completed sessions."""
        manager = get_session_manager()
        session = BacktestSession(
            session_id="test-s4",
            agent_type="llm",
            status=BacktestStatus.COMPLETED
        )
        manager._sessions[session.session_id] = session
        result = manager.cancel_session(session.session_id)
        assert result is False
        assert session.cancel_requested is False
        assert session.stop_requested is False

    def test_cancel_session_noop_for_cancelled(self):
        """Test that cancel_session has no effect on already cancelled sessions."""
        manager = get_session_manager()
        session = BacktestSession(
            session_id="test-s5",
            agent_type="llm",
            status=BacktestStatus.CANCELLED
        )
        manager._sessions[session.session_id] = session
        result = manager.cancel_session(session.session_id)
        assert result is False


class TestCheckStopRequested:
    """Test suite for check_stop_requested behavior."""

    def test_check_stop_requested_detects_cancel_flag(self):
        """Test that check_stop_requested detects cancel_requested flag."""
        from backtest_process import check_stop_requested
        with patch('backtest_process.load_state') as mock_load:
            mock_load.return_value = {"cancel_requested": True, "stop_requested": False}
            assert check_stop_requested("test") is True

    def test_check_stop_requested_detects_stop_flag(self):
        """Test that check_stop_requested detects stop_requested flag."""
        from backtest_process import check_stop_requested
        with patch('backtest_process.load_state') as mock_load:
            mock_load.return_value = {"cancel_requested": False, "stop_requested": True}
            assert check_stop_requested("test") is True

    def test_check_stop_requested_false_when_no_flag(self):
        """Test that check_stop_requested returns False when no flag is set."""
        from backtest_process import check_stop_requested
        with patch('backtest_process.load_state') as mock_load:
            mock_load.return_value = {"cancel_requested": False, "stop_requested": False}
            assert check_stop_requested("test") is False

    def test_check_stop_requested_handles_none(self):
        """Test that check_stop_requested handles None state."""
        from backtest_process import check_stop_requested
        with patch('backtest_process.load_state') as mock_load:
            mock_load.return_value = None
            assert check_stop_requested("test") is False
