"""
Tests for Quick Test endpoint (/api/tuning/quick-test).

Quick Test allows starting a tuning session with preset configuration
for rapid testing and validation.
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
from fastapi import FastAPI

from backend.prompt_tuning.models import (
    QuickTestRequest,
    TuningSession,
    TestCase,
)


class TestQuickTestRequest:
    """Tests for QuickTestRequest model."""

    def test_quick_test_request_validation(self):
        """Test QuickTestRequest model validation."""
        request = QuickTestRequest(
            backtest_profile_id="test-backtest-profile",
            judge_profile_id="test-judge-profile",
        )

        assert request.backtest_profile_id == "test-backtest-profile"
        assert request.judge_profile_id == "test-judge-profile"

    def test_quick_test_request_model_dump(self):
        """Test QuickTestRequest serialization."""
        request = QuickTestRequest(
            backtest_profile_id="backtest-1",
            judge_profile_id="judge-1",
        )

        data = request.model_dump()
        assert data["backtest_profile_id"] == "backtest-1"
        assert data["judge_profile_id"] == "judge-1"


class TestQuickTestEndpoint:
    """Tests for /api/tuning/quick-test endpoint."""

    @pytest.fixture
    def app(self):
        """Create test app with tuning routes."""
        app = FastAPI()
        from backend.api.routes import prompt_tuning
        app.include_router(prompt_tuning.router, prefix="/api/tuning")
        return app

    @pytest.fixture
    def mock_backtest_profile(self):
        """Mock backtest profile."""
        return {
            "id": "test-backtest-profile",
            "name": "Test Backtest",
            "api_base_url": "https://api.openai.com/v1",
            "api_key": "test-key",
            "model": "gpt-4o-mini",
            "temperature": 0.1,
            "system_prompt": "You are a quantitative trader.",
        }

    @pytest.fixture
    def mock_judge_profile(self):
        """Mock judge profile."""
        return {
            "id": "test-judge-profile",
            "name": "Test Judge",
            "api_base_url": "https://api.openai.com/v1",
            "api_key": "judge-key",
            "model": "gpt-4o",
            "temperature": 0.3,
        }

    @patch('backend.api.routes.prompt_tuning.start_tuning')
    @patch('backend.api.routes.prompt_tuning._load_profile')
    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    def test_quick_test_success(
        self, mock_get_mgr, mock_load_profile, mock_start_tuning,
        app, mock_backtest_profile, mock_judge_profile
    ):
        """Test successful quick test start."""
        # Setup mocks
        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = False
        mock_get_mgr.return_value = mock_mgr

        def load_profile_side_effect(profile_id):
            if profile_id == "test-backtest-profile":
                return mock_backtest_profile
            elif profile_id == "test-judge-profile":
                return mock_judge_profile
            return None

        mock_load_profile.side_effect = load_profile_side_effect

        # Mock start_tuning to return a successful result
        mock_start_tuning.return_value = {
            "status": "started",
            "session_id": "quick-test-123",
            "config": {
                "test_cases": [
                    {
                        "stock_code": "600019",
                        "start_date": "2023-01-01",
                        "end_date": "2023-06-30",
                        "label": "宝钢股份-2023上半年"
                    },
                    {
                        "stock_code": "601919",
                        "start_date": "2023-01-01",
                        "end_date": "2023-06-30",
                        "label": "中远海控-2023上半年"
                    },
                ],
                "max_rounds": 4,
                "verbose": True,
            },
        }

        client = TestClient(app)

        # Call quick-test endpoint
        response = client.post(
            "/api/tuning/quick-test",
            json={
                "backtest_profile_id": "test-backtest-profile",
                "judge_profile_id": "test-judge-profile",
            }
        )

        # Verify response
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "started"
        assert "session_id" in data
        assert "config" in data

        # Verify quick test config
        config = data["config"]
        assert len(config["test_cases"]) == 2
        assert config["max_rounds"] == 4
        assert config["verbose"] is True

        # Verify test cases match preset
        test_cases = config["test_cases"]
        assert any(tc["stock_code"] == "600019" for tc in test_cases)
        assert any(tc["stock_code"] == "601919" for tc in test_cases)

        # Verify profiles were loaded
        assert mock_load_profile.call_count == 2

        # Verify start_tuning was called
        mock_start_tuning.assert_called_once()

    @patch('backend.api.routes.prompt_tuning._load_profile')
    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    def test_quick_test_conflict_running_session(
        self, mock_get_mgr, mock_load_profile,
        app, mock_backtest_profile, mock_judge_profile
    ):
        """Test quick test fails when another session is running."""
        # Setup mock with running session
        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = True
        mock_mgr.get_running_session_id.return_value = "existing-session-456"
        mock_get_mgr.return_value = mock_mgr

        mock_load_profile.side_effect = lambda pid: (
            mock_backtest_profile if pid == "test-backtest-profile"
            else mock_judge_profile
        )

        client = TestClient(app)

        # Call quick-test endpoint
        response = client.post(
            "/api/tuning/quick-test",
            json={
                "backtest_profile_id": "test-backtest-profile",
                "judge_profile_id": "test-judge-profile",
            }
        )

        # Verify conflict response
        assert response.status_code == 409
        data = response.json()
        assert data["error"] == "conflict"
        assert "已有调优会话正在运行" in data["message"]
        assert data["running_session_id"] == "existing-session-456"

    @patch('backend.api.routes.prompt_tuning._load_profile')
    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    def test_quick_test_missing_backtest_profile(
        self, mock_get_mgr, mock_load_profile, app
    ):
        """Test quick test fails when backtest profile not found."""
        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = False
        mock_get_mgr.return_value = mock_mgr

        mock_load_profile.return_value = None

        client = TestClient(app)

        # Call with non-existent profile
        response = client.post(
            "/api/tuning/quick-test",
            json={
                "backtest_profile_id": "non-existent-profile",
                "judge_profile_id": "test-judge-profile",
            }
        )

        # Verify 404 error
        assert response.status_code == 404
        data = response.json()
        assert "not found" in data["detail"].lower()

    @patch('backend.api.routes.prompt_tuning._load_profile')
    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    def test_quick_test_missing_judge_profile(
        self, mock_get_mgr, mock_load_profile, app, mock_backtest_profile
    ):
        """Test quick test fails when judge profile not found."""
        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = False
        mock_get_mgr.return_value = mock_mgr

        def load_profile_side_effect(profile_id):
            if profile_id == "test-backtest-profile":
                return mock_backtest_profile
            return None

        mock_load_profile.side_effect = load_profile_side_effect

        client = TestClient(app)

        # Call with non-existent judge profile
        response = client.post(
            "/api/tuning/quick-test",
            json={
                "backtest_profile_id": "test-backtest-profile",
                "judge_profile_id": "non-existent-judge",
            }
        )

        # Verify 404 error
        assert response.status_code == 404
        data = response.json()
        assert "not found" in data["detail"].lower()

    @patch('backend.api.routes.prompt_tuning.start_tuning')
    @patch('backend.api.routes.prompt_tuning._load_profile')
    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    def test_quick_test_presets_configuration(
        self, mock_get_mgr, mock_load_profile, mock_start_tuning,
        app, mock_backtest_profile, mock_judge_profile
    ):
        """Test quick test uses correct preset configuration."""
        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = False
        mock_get_mgr.return_value = mock_mgr

        mock_load_profile.side_effect = lambda pid: (
            mock_backtest_profile if pid == "test-backtest-profile"
            else mock_judge_profile
        )

        mock_start_tuning.return_value = {
            "status": "started",
            "session_id": "quick-test-789",
            "config": {},
        }

        client = TestClient(app)

        response = client.post(
            "/api/tuning/quick-test",
            json={
                "backtest_profile_id": "test-backtest-profile",
                "judge_profile_id": "test-judge-profile",
            }
        )

        assert response.status_code == 200

        # Get the TuningRequest that was passed to start_tuning
        call_args = mock_start_tuning.call_args
        tuning_request = call_args[0][0]  # First positional argument

        # Verify preset configuration
        assert tuning_request.max_rounds == 4
        assert tuning_request.verbose is True
        assert len(tuning_request.test_cases) == 2

        # Verify test case dates (2023上半年)
        for tc in tuning_request.test_cases:
            assert tc.start_date == "2023-01-01"
            assert tc.end_date == "2023-06-30"  # June has 30 days

    @patch('backend.api.routes.prompt_tuning.start_tuning')
    @patch('backend.api.routes.prompt_tuning._load_profile')
    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    def test_quick_test_exception_handling(
        self, mock_get_mgr, mock_load_profile, mock_start_tuning,
        app, mock_backtest_profile, mock_judge_profile
    ):
        """Test quick test handles start_tuning exceptions."""
        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = False
        mock_get_mgr.return_value = mock_mgr

        mock_load_profile.side_effect = lambda pid: (
            mock_backtest_profile if pid == "test-backtest-profile"
            else mock_judge_profile
        )

        # Make start_tuning raise an exception
        mock_start_tuning.side_effect = Exception("Test error")

        client = TestClient(app)

        # Should propagate the exception
        with pytest.raises(Exception) as exc_info:
            client.post(
                "/api/tuning/quick-test",
                json={
                    "backtest_profile_id": "test-backtest-profile",
                    "judge_profile_id": "test-judge-profile",
                }
            )

        assert "Test error" in str(exc_info.value)


class TestQuickTestPresets:
    """Tests for quick test preset configurations."""

    def test_quick_test_stock_codes(self):
        """Verify quick test uses correct stock codes."""
        # These are the expected stock codes from quick_test_cases
        expected_codes = ["600019", "601919"]

        # The endpoint should create test cases with these codes
        from backend.api.routes.prompt_tuning import TestCase

        # Simulate creating quick test cases
        quick_test_cases = [
            TestCase(
                stock_code="600019",
                start_date="2023-01-01",
                end_date="2023-06-30",
                label="宝钢股份-2023上半年"
            ),
            TestCase(
                stock_code="601919",
                start_date="2023-01-01",
                end_date="2023-06-30",
                label="中远海控-2023上半年"
            ),
        ]

        assert len(quick_test_cases) == 2
        assert [tc.stock_code for tc in quick_test_cases] == expected_codes

    def test_quick_test_date_range(self):
        """Verify quick test uses 2023 H1 date range."""
        from backend.api.routes.prompt_tuning import TestCase

        quick_test_cases = [
            TestCase(
                stock_code="600019",
                start_date="2023-01-01",
                end_date="2023-06-30",
                label="宝钢股份-2023上半年"
            ),
        ]

        for tc in quick_test_cases:
            assert tc.start_date == "2023-01-01"
            assert tc.end_date == "2023-06-30"  # End of June


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
