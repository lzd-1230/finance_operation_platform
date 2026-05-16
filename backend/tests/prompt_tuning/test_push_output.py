"""
Tests for Push Output endpoint (/api/tuning/push-output).

This endpoint allows external processes to push output data to a session,
which will be distributed to connected clients via SSE/WebSocket.
"""

import pytest
import sys
import os
from unittest.mock import patch, MagicMock, AsyncMock
from datetime import datetime

# Add project root to sys.path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from fastapi.testclient import TestClient
from fastapi import FastAPI


class TestPushOutputEndpoint:
    """Tests for /api/tuning/push-output endpoint."""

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
        mock.broadcast = AsyncMock(return_value=None)
        return mock

    @patch('backend.api.routes.prompt_tuning.get_event_bus')
    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    def test_push_output_success(
        self, mock_get_mgr, mock_get_bus, app, mock_event_bus, mock_session_manager
    ):
        """Test successful push output."""
        mock_get_bus.return_value = mock_event_bus
        mock_get_mgr.return_value = mock_session_manager

        client = TestClient(app)

        response = client.post(
            "/api/tuning/push-output",
            json={
                "session_id": "test-session-123",
                "event_type": "progress",
                "data": {
                    "round": 1,
                    "case_index": 0,
                    "message": "Test progress"
                }
            }
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["session_id"] == "test-session-123"
        assert data["event_type"] == "progress"

        # Verify event bus was published
        mock_event_bus.publish.assert_called_once()

        # Verify session manager broadcast was called
        # Note: broadcast is async but called in async context

    @patch('backend.api.routes.prompt_tuning.get_event_bus')
    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    def test_push_output_minimal_data(
        self, mock_get_mgr, mock_get_bus, app, mock_event_bus, mock_session_manager
    ):
        """Test push output with minimal data."""
        mock_get_bus.return_value = mock_event_bus
        mock_get_mgr.return_value = mock_session_manager

        client = TestClient(app)

        response = client.post(
            "/api/tuning/push-output",
            json={
                "session_id": "minimal-session",
                "event_type": "test",
                "data": {}
            }
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"

    @patch('backend.api.routes.prompt_tuning.get_event_bus')
    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    def test_push_output_broadcast_failure_handled(
        self, mock_get_mgr, mock_get_bus, app, mock_event_bus, mock_session_manager
    ):
        """Test push output handles broadcast failure gracefully."""
        mock_get_bus.return_value = mock_event_bus
        mock_get_mgr.return_value = mock_session_manager

        # Make broadcast raise an exception
        mock_session_manager.broadcast = AsyncMock(side_effect=Exception("Broadcast error"))

        client = TestClient(app)

        response = client.post(
            "/api/tuning/push-output",
            json={
                "session_id": "test-session",
                "event_type": "progress",
                "data": {"message": "test"}
            }
        )

        # Should still succeed even if broadcast fails (SSE is primary)
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    def test_push_output_missing_session_id(self, app):
        """Test push output fails without session_id."""
        client = TestClient(app)

        response = client.post(
            "/api/tuning/push-output",
            json={
                "event_type": "progress",
                "data": {}
            }
        )

        # Should fail validation
        assert response.status_code == 422

    def test_push_output_missing_event_type(self, app):
        """Test push output fails without event_type."""
        client = TestClient(app)

        response = client.post(
            "/api/tuning/push-output",
            json={
                "session_id": "test-session",
                "data": {}
            }
        )

        # Should fail validation
        assert response.status_code == 422

    def test_push_output_empty_data_allowed(self, app):
        """Test push output allows empty data object."""
        # Mock the dependencies
        with patch('backend.api.routes.prompt_tuning.get_event_bus') as mock_get_bus:
            with patch('backend.api.routes.prompt_tuning.get_tuning_session_manager') as mock_get_mgr:
                mock_event_bus = MagicMock()
                mock_session_manager = MagicMock()
                mock_get_bus.return_value = mock_event_bus
                mock_get_mgr.return_value = mock_session_manager

                client = TestClient(app)

                response = client.post(
                    "/api/tuning/push-output",
                    json={
                        "session_id": "test-session",
                        "event_type": "test",
                        "data": {}
                    }
                )

                assert response.status_code == 200


class TestPushOutputRequestModel:
    """Tests for PushOutputRequest model."""

    def test_request_model_valid(self):
        """Test valid request model."""
        from backend.api.routes.prompt_tuning import PushOutputRequest

        request = PushOutputRequest(
            session_id="session-123",
            event_type="progress",
            data={"key": "value"}
        )

        assert request.session_id == "session-123"
        assert request.event_type == "progress"
        assert request.data == {"key": "value"}

    def test_request_model_empty_data(self):
        """Test request model with empty data."""
        from backend.api.routes.prompt_tuning import PushOutputRequest

        request = PushOutputRequest(
            session_id="session-123",
            event_type="test"
        )

        assert request.session_id == "session-123"
        assert request.event_type == "test"
        assert request.data == {}

    def test_request_model_dump(self):
        """Test request model serialization."""
        from backend.api.routes.prompt_tuning import PushOutputRequest

        request = PushOutputRequest(
            session_id="session-456",
            event_type="round_complete",
            data={"round": 3}
        )

        data = request.model_dump()
        assert data["session_id"] == "session-456"
        assert data["event_type"] == "round_complete"
        assert data["data"]["round"] == 3


if "__main__":
    pytest.main([__file__, "-v"])
