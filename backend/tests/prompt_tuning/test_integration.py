"""
Integration tests for Prompt Tuning API endpoints.

Tests cover the full tuning flow with mocked dependencies.
"""

import pytest
import sys
import os
import asyncio
from unittest.mock import patch, MagicMock, AsyncMock
from datetime import datetime

# Add project root to sys.path (go up 4 levels from test file)
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from fastapi.testclient import TestClient
from fastapi import FastAPI, BackgroundTasks

# Import models
from backend.prompt_tuning.models import (
    TuningRequest,
    TuningSession,
    TestCase,
    JudgeLLMConfig,
    ScoringWeights,
    DetailCaptureConfig,
)


@pytest.fixture
def app():
    """Create test app with prompt tuning routes."""
    app = FastAPI()
    from backend.api.routes import prompt_tuning

    app.include_router(prompt_tuning.router, prefix="/api/tuning")
    return app


@pytest.fixture
def client(app):
    """Create test client."""
    return TestClient(app)


@pytest.fixture
def mock_profile():
    """Mock backtest profile."""
    return {
        "id": "test-profile",
        "name": "Test Profile",
        "api_base_url": "https://api.openai.com/v1",
        "api_key": "test-key",
        "model": "gpt-4o-mini",
        "system_prompt": "You are a trader.",
    }


@pytest.fixture
def mock_judge_profile():
    """Mock judge profile."""
    return {
        "id": "judge-profile",
        "name": "Judge Profile",
        "api_base_url": "https://api.openai.com/v1",
        "api_key": "judge-key",
        "model": "gpt-4o-mini",
        "system_prompt": "You are a judge.",
    }


class TestTuningStartAPI:
    """Tests for /start endpoint."""

    @patch("backend.api.routes.prompt_tuning._load_profile")
    @patch("backend.api.routes.prompt_tuning._run_tuning_subprocess")
    @patch("backend.prompt_tuning.state_manager.TuningStateManager.save_session")
    def test_start_tuning_success(
        self, mock_save, mock_run_bg, mock_load_profile, client, mock_profile
    ):
        """Test successful tuning start."""
        mock_load_profile.return_value = mock_profile
        mock_save.return_value = True

        request_data = {
            "test_cases": [
                {
                    "stock_code": "600019",
                    "start_date": "2024-01-01",
                    "end_date": "2024-06-30",
                }
            ],
            "backtest_profile_id": "test-profile",
            "max_rounds": 3,
            "initial_system_prompt": "Test prompt",
        }

        response = client.post("/api/tuning/start", json=request_data)

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "started"
        assert "session_id" in data
        assert "config" in data
        mock_run_bg.assert_called_once()

    @patch("backend.api.routes.prompt_tuning._load_profile")
    def test_start_tuning_profile_not_found(self, mock_load_profile, client):
        """Test starting with non-existent profile."""
        mock_load_profile.return_value = None

        request_data = {
            "test_cases": [
                {
                    "stock_code": "600019",
                    "start_date": "2024-01-01",
                    "end_date": "2024-06-30",
                }
            ],
            "backtest_profile_id": "non-existent-profile",
        }

        response = client.post("/api/tuning/start", json=request_data)
        assert response.status_code == 404

    @patch("backend.api.routes.prompt_tuning._load_profile")
    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    @patch("backend.api.routes.prompt_tuning._run_tuning_subprocess")
    def test_start_tuning_conflict(
        self, mock_run_bg, mock_get_mgr, mock_load_profile, client, mock_profile
    ):
        """Test starting when another session is running."""
        mock_load_profile.return_value = mock_profile

        # Mock running session
        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = True
        mock_mgr.get_running_session_id.return_value = "existing-session"
        mock_get_mgr.return_value = mock_mgr

        request_data = {
            "test_cases": [
                {
                    "stock_code": "600019",
                    "start_date": "2024-01-01",
                    "end_date": "2024-06-30",
                }
            ],
            "backtest_profile_id": "test-profile",
        }

        response = client.post("/api/tuning/start", json=request_data)
        assert response.status_code == 409
        data = response.json()
        assert data["error"] == "conflict"
        assert "existing-session" in data["message"]


class TestQuickTestAPI:
    """Tests for /quick-test endpoint."""

    @patch("backend.api.routes.prompt_tuning._load_profile")
    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    @patch("backend.api.routes.prompt_tuning.start_tuning")
    def test_quick_test_success(
        self,
        mock_start_tuning,
        mock_get_mgr,
        mock_load_profile,
        client,
        mock_profile,
        mock_judge_profile,
    ):
        """Test quick test mode."""
        mock_load_profile.side_effect = [mock_profile, mock_judge_profile]
        mock_mgr = MagicMock()
        mock_mgr.has_running_session.return_value = False
        mock_get_mgr.return_value = mock_mgr

        mock_start_tuning.return_value = {
            "status": "started",
            "session_id": "test-session",
        }

        request_data = {
            "backtest_profile_id": "test-profile",
            "judge_profile_id": "judge-profile",
        }

        response = client.post("/api/tuning/quick-test", json=request_data)

        assert response.status_code == 200
        mock_start_tuning.assert_called_once()

        # Verify the request was built correctly
        call_args = mock_start_tuning.call_args
        tuning_request = call_args[0][0]  # First positional arg
        assert len(tuning_request.test_cases) == 2  # Quick test uses 2 preset cases
        assert tuning_request.max_rounds == 4  # Quick test uses 4 rounds


class TestSessionManagementAPI:
    """Tests for session management endpoints."""

    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    def test_list_sessions(self, mock_get_mgr, client):
        """Test listing all sessions."""
        mock_mgr = MagicMock()
        mock_session = MagicMock()
        mock_session.to_summary_dict.return_value = {
            "session_id": "test-1",
            "status": "completed",
        }
        mock_mgr.list_all_sessions.return_value = [mock_session]
        mock_get_mgr.return_value = mock_mgr

        response = client.get("/api/tuning/sessions")

        assert response.status_code == 200
        data = response.json()
        assert "sessions" in data
        assert len(data["sessions"]) == 1

    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    def test_get_session_success(self, mock_get_mgr, client):
        """Test getting session details."""
        mock_mgr = MagicMock()
        mock_session = MagicMock()
        mock_session.to_dict.return_value = {
            "session_id": "test-1",
            "status": "completed",
        }
        mock_mgr.get_session.return_value = mock_session
        mock_get_mgr.return_value = mock_mgr

        response = client.get("/api/tuning/sessions/test-1")

        assert response.status_code == 200
        data = response.json()
        assert data["session_id"] == "test-1"
        mock_session.to_dict.assert_called_once_with(view="compact")

    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    def test_get_session_full_view(self, mock_get_mgr, client):
        """Test getting full session details via view=full."""
        mock_mgr = MagicMock()
        mock_session = MagicMock()
        mock_session.to_dict.return_value = {
            "session_id": "test-1",
            "status": "completed",
            "view": "full",
        }
        mock_mgr.get_session.return_value = mock_session
        mock_get_mgr.return_value = mock_mgr

        response = client.get("/api/tuning/sessions/test-1?view=full")

        assert response.status_code == 200
        data = response.json()
        assert data["view"] == "full"
        mock_session.to_dict.assert_called_once_with(view="full")

    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    def test_get_session_not_found(self, mock_get_mgr, client):
        """Test getting non-existent session."""
        mock_mgr = MagicMock()
        mock_mgr.get_session.return_value = None
        mock_get_mgr.return_value = mock_mgr

        response = client.get("/api/tuning/sessions/non-existent")
        assert response.status_code == 404

    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    def test_stop_session_running(self, mock_get_mgr, client):
        """Test stopping a running session."""
        mock_mgr = MagicMock()
        mock_session = MagicMock()
        mock_session.status = "running"
        mock_mgr.get_session.return_value = mock_session
        mock_get_mgr.return_value = mock_mgr

        response = client.post("/api/tuning/sessions/test-1/stop")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "cancelled"
        mock_mgr.request_cancel.assert_called_once_with("test-1")

    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    def test_stop_session_not_running(self, mock_get_mgr, client):
        """Test stopping a non-running session."""
        mock_mgr = MagicMock()
        mock_session = MagicMock()
        mock_session.status = "completed"
        mock_mgr.get_session.return_value = mock_session
        mock_get_mgr.return_value = mock_mgr

        response = client.post("/api/tuning/sessions/test-1/stop")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "not_running"

    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    @patch("backend.api.routes.prompt_tuning.get_tuning_state_manager")
    def test_delete_session_success(
        self, mock_get_state_mgr, mock_get_session_mgr, client
    ):
        """Test deleting a completed session."""
        mock_session_mgr = MagicMock()
        mock_session = MagicMock()
        mock_session.status = "completed"
        mock_session_mgr.get_session.return_value = mock_session

        mock_state_mgr = MagicMock()
        mock_state_mgr.delete_session.return_value = True

        mock_get_session_mgr.return_value = mock_session_mgr
        mock_get_state_mgr.return_value = mock_state_mgr

        response = client.delete("/api/tuning/sessions/test-1")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "deleted"
        mock_session_mgr.remove_session.assert_called_once_with("test-1")

    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    def test_delete_running_session(self, mock_get_mgr, client):
        """Test deleting a running session should fail."""
        mock_mgr = MagicMock()
        mock_session = MagicMock()
        mock_session.status = "running"
        mock_session.session_id = "test-1"
        # Mock _running_tasks to return a task that is not done
        mock_task = MagicMock()
        mock_task.done.return_value = False
        mock_mgr._running_tasks.get.return_value = mock_task
        mock_mgr.get_session.return_value = mock_session
        mock_get_mgr.return_value = mock_mgr

        response = client.delete("/api/tuning/sessions/test-1")

        assert response.status_code == 409
        data = response.json()
        assert data["error"] == "conflict"


class TestBestPromptAPI:
    """Tests for best prompt endpoints."""

    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    def test_get_best_prompt_success(self, mock_get_mgr, client):
        """Test getting best prompt."""
        mock_mgr = MagicMock()
        mock_session = MagicMock()
        mock_session.best_round = 2
        mock_session.best_score = 0.85
        mock_session.best_prompt = "Best prompt ever"
        mock_mgr.get_session.return_value = mock_session
        mock_get_mgr.return_value = mock_mgr

        response = client.get("/api/tuning/sessions/test-1/best-prompt")

        assert response.status_code == 200
        data = response.json()
        assert data["best_round"] == 2
        assert data["best_score"] == 0.85
        assert data["best_prompt"] == "Best prompt ever"

    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    def test_get_best_prompt_no_best(self, mock_get_mgr, client):
        """Test getting best prompt when none exists."""
        mock_mgr = MagicMock()
        mock_session = MagicMock()
        mock_session.best_round = -1
        mock_mgr.get_session.return_value = mock_session
        mock_get_mgr.return_value = mock_mgr

        response = client.get("/api/tuning/sessions/test-1/best-prompt")

        assert response.status_code == 400
        data = response.json()
        assert data["error"] == "no_best"

    @patch("backend.api.routes.prompt_tuning.get_tuning_session_manager")
    @patch("backend.api.routes.prompt_tuning._load_profile")
    @patch("backend.api.routes.prompt_tuning._save_profile")
    def test_apply_best_prompt_success(
        self, mock_save_profile, mock_load_profile, mock_get_mgr, client
    ):
        """Test applying best prompt to profile."""
        mock_mgr = MagicMock()
        mock_session = MagicMock()
        mock_session.best_round = 1
        mock_session.best_prompt = "Optimized prompt"
        mock_mgr.get_session.return_value = (
            mock_session  # Return mock_session, not mock_mgr
        )
        mock_get_mgr.return_value = mock_mgr

        mock_profile = {
            "id": "target-profile",
            "name": "Target Profile",
            "system_prompt": "Old prompt",
        }
        mock_load_profile.return_value = mock_profile

        response = client.post(
            "/api/tuning/sessions/test-1/apply-best",
            json={"profile_id": "target-profile"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "applied"
        assert data["profile_id"] == "target-profile"
        # Verify profile was updated
        assert mock_profile["system_prompt"] == "Optimized prompt"
        mock_save_profile.assert_called_once()


class TestAnalysisAPI:
    """Tests for analysis endpoints."""

    @patch("backend.api.routes.prompt_tuning.get_case_metrics")
    def test_analysis_case_metrics(self, mock_get_case_metrics, client):
        """Test case metrics analysis endpoint."""
        mock_get_case_metrics.return_value = {
            "metrics": [
                {
                    "stock_code": "600019",
                    "composite_score": 0.75,
                    "total_return": 0.10,
                }
            ]
        }

        response = client.get("/api/tuning/sessions/test-1/analysis/case-metrics")

        assert response.status_code == 200
        data = response.json()
        assert "metrics" in data

    @patch("backend.api.routes.prompt_tuning.get_case_metrics")
    def test_analysis_case_metrics_error(self, mock_get_case_metrics, client):
        """Test case metrics with general error."""
        # Use error message without "not found" to get 400
        mock_get_case_metrics.side_effect = Exception("Invalid session data")

        response = client.get("/api/tuning/sessions/test-1/analysis/case-metrics")

        assert response.status_code == 400

    @patch("backend.api.routes.prompt_tuning.get_underperform_steps")
    def test_analysis_underperform_steps(self, mock_get_underperform, client):
        """Test underperform steps analysis endpoint."""
        mock_get_underperform.return_value = {
            "steps": [5, 6, 7],
            "count": 3,
        }

        response = client.get(
            "/api/tuning/sessions/test-1/analysis/underperform-steps?min_consecutive=2"
        )

        assert response.status_code == 200
        data = response.json()
        assert "steps" in data

    @patch("backend.api.routes.prompt_tuning.get_step_details")
    def test_analysis_step_details(self, mock_get_step_details, client):
        """Test step details analysis endpoint."""
        mock_get_step_details.return_value = {
            "step": 10,
            "date": "2024-01-15",
            "action": 0.5,
            "reasoning": "Buy signal",
        }

        response = client.get(
            "/api/tuning/sessions/test-1/analysis/step-details?step=10"
        )

        assert response.status_code == 200
        data = response.json()
        assert data["step"] == 10

    @patch("backend.api.routes.prompt_tuning.compare_sessions_and_prompts")
    def test_analysis_compare(self, mock_compare, client):
        """Test comparison analysis endpoint."""
        mock_compare.return_value = {
            "current_session": {"score": 0.75},
            "best_historical": {"score": 0.80},
            "recommendation": "Continue tuning",
        }

        response = client.get("/api/tuning/sessions/test-1/analysis/compare?top_k=5")

        assert response.status_code == 200
        data = response.json()
        assert "current_session" in data


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
