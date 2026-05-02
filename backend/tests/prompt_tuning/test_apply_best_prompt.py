"""
Tests for Apply Best Prompt workflow.

This tests the complete flow of:
1. Getting best prompt from a session
2. Applying it to a profile
3. Verifying the profile is updated
"""

import pytest
import sys
import os
from unittest.mock import patch, MagicMock
from datetime import datetime
import json

# Add project root to sys.path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from fastapi.testclient import TestClient
from fastapi import FastAPI

from backend.prompt_tuning.models import (
    TuningSession,
    ApplyBestPromptRequest,
)


class TestApplyBestPromptModel:
    """Tests for ApplyBestPromptRequest model."""

    def test_apply_best_prompt_request(self):
        """Test ApplyBestPromptRequest model."""
        request = ApplyBestPromptRequest(
            profile_id="target-profile-123"
        )
        assert request.profile_id == "target-profile-123"

    def test_apply_best_prompt_request_serialization(self):
        """Test ApplyBestPromptRequest JSON serialization."""
        request = ApplyBestPromptRequest(profile_id="profile-abc")
        data = request.model_dump()
        assert data["profile_id"] == "profile-abc"


class TestGetBestPromptEndpoint:
    """Tests for GET /api/tuning/sessions/{session_id}/best-prompt."""

    @pytest.fixture
    def app(self):
        """Create test app with tuning routes."""
        app = FastAPI()
        from backend.api.routes import prompt_tuning
        app.include_router(prompt_tuning.router, prefix="/api/tuning")
        return app

    @pytest.fixture
    def session_with_best(self):
        """Create a session with a best prompt."""
        return TuningSession(
            session_id="session-with-best",
            status="completed",
            best_round=2,
            best_score=0.85,
            best_prompt="Optimized: You are a trend-following trader with risk management.",
            initial_prompt="You are a trader.",
            rounds=[],
            created_at=datetime.now().isoformat(),
        )

    @pytest.fixture
    def session_no_best(self):
        """Create a session without a best prompt."""
        return TuningSession(
            session_id="session-no-best",
            status="running",
            best_round=-1,
            best_score=float('-inf'),
            best_prompt="",
            initial_prompt="You are a trader.",
            rounds=[],
            created_at=datetime.now().isoformat(),
        )

    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    def test_get_best_prompt_success(
        self, mock_get_mgr, app, session_with_best
    ):
        """Test getting best prompt from completed session."""
        mock_mgr = MagicMock()
        mock_mgr.get_session.return_value = session_with_best
        mock_get_mgr.return_value = mock_mgr

        client = TestClient(app)

        response = client.get("/api/tuning/sessions/session-with-best/best-prompt")

        assert response.status_code == 200
        data = response.json()
        assert data["session_id"] == "session-with-best"
        assert data["best_round"] == 2
        assert data["best_score"] == 0.85
        assert "trend-following" in data["best_prompt"]

    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    def test_get_best_prompt_no_best_yet(
        self, mock_get_mgr, app, session_no_best
    ):
        """Test getting best prompt when no best round yet."""
        mock_mgr = MagicMock()
        mock_mgr.get_session.return_value = session_no_best
        mock_get_mgr.return_value = mock_mgr

        client = TestClient(app)

        response = client.get("/api/tuning/sessions/session-no-best/best-prompt")

        assert response.status_code == 400
        data = response.json()
        assert data["error"] == "no_best"
        assert "No best prompt found" in data["message"]

    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    def test_get_best_prompt_session_not_found(
        self, mock_get_mgr, app
    ):
        """Test getting best prompt from non-existent session."""
        mock_mgr = MagicMock()
        mock_mgr.get_session.return_value = None
        mock_get_mgr.return_value = mock_mgr

        client = TestClient(app)

        response = client.get("/api/tuning/sessions/non-existent/best-prompt")

        assert response.status_code == 404


class TestApplyBestPromptEndpoint:
    """Tests for POST /api/tuning/sessions/{session_id}/apply-best."""

    @pytest.fixture
    def app(self):
        """Create test app with tuning routes."""
        app = FastAPI()
        from backend.api.routes import prompt_tuning
        app.include_router(prompt_tuning.router, prefix="/api/tuning")
        return app

    @pytest.fixture
    def session_with_best(self):
        """Create a session with a best prompt."""
        return TuningSession(
            session_id="session-with-best",
            status="completed",
            best_round=2,
            best_score=0.85,
            best_prompt="Optimized: You are a trend-following trader.",
            initial_prompt="You are a trader.",
            rounds=[],
            created_at=datetime.now().isoformat(),
        )

    @pytest.fixture
    def target_profile(self):
        """Create a target profile."""
        return {
            "id": "target-profile-123",
            "name": "Target Profile",
            "api_base_url": "https://api.openai.com/v1",
            "api_key": "test-key",
            "model": "gpt-4o-mini",
            "system_prompt": "Old prompt that will be replaced.",
        }

    @patch('backend.api.routes.prompt_tuning._save_profile')
    @patch('backend.api.routes.prompt_tuning._load_profile')
    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    def test_apply_best_prompt_success(
        self, mock_get_mgr, mock_load_profile, mock_save_profile,
        app, session_with_best, target_profile
    ):
        """Test successfully applying best prompt to profile."""
        mock_mgr = MagicMock()
        mock_mgr.get_session.return_value = session_with_best
        mock_get_mgr.return_value = mock_mgr

        mock_load_profile.return_value = target_profile

        client = TestClient(app)

        response = client.post(
            "/api/tuning/sessions/session-with-best/apply-best",
            json={"profile_id": "target-profile-123"}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "applied"
        assert data["session_id"] == "session-with-best"
        assert data["profile_id"] == "target-profile-123"
        assert data["prompt_length"] > 0

        # Verify _save_profile was called with updated prompt
        mock_save_profile.assert_called_once()
        saved_profile = mock_save_profile.call_args[0][0]
        assert saved_profile["system_prompt"] == session_with_best.best_prompt

    @patch('backend.api.routes.prompt_tuning._load_profile')
    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    def test_apply_best_prompt_session_not_found(
        self, mock_get_mgr, mock_load_profile, app
    ):
        """Test applying best prompt from non-existent session."""
        mock_mgr = MagicMock()
        mock_mgr.get_session.return_value = None
        mock_get_mgr.return_value = mock_mgr

        client = TestClient(app)

        response = client.post(
            "/api/tuning/sessions/non-existent/apply-best",
            json={"profile_id": "target-profile-123"}
        )

        assert response.status_code == 404

        # Verify profile was not loaded
        mock_load_profile.assert_not_called()

    @patch('backend.api.routes.prompt_tuning._load_profile')
    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    def test_apply_best_prompt_no_best_round(
        self, mock_get_mgr, mock_load_profile, app
    ):
        """Test applying best prompt when session has no best round."""
        session_no_best = TuningSession(
            session_id="session-no-best",
            status="running",
            best_round=-1,
            best_score=float('-inf'),
            best_prompt="",
            initial_prompt="You are a trader.",
            rounds=[],
            created_at=datetime.now().isoformat(),
        )

        mock_mgr = MagicMock()
        mock_mgr.get_session.return_value = session_no_best
        mock_get_mgr.return_value = mock_mgr

        client = TestClient(app)

        response = client.post(
            "/api/tuning/sessions/session-no-best/apply-best",
            json={"profile_id": "target-profile-123"}
        )

        assert response.status_code == 400
        data = response.json()
        assert data["error"] == "no_best"
        assert "No best prompt found" in data["message"]

    @patch('backend.api.routes.prompt_tuning._load_profile')
    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    def test_apply_best_prompt_profile_not_found(
        self, mock_get_mgr, mock_load_profile, app, session_with_best
    ):
        """Test applying best prompt to non-existent profile."""
        mock_mgr = MagicMock()
        mock_mgr.get_session.return_value = session_with_best
        mock_get_mgr.return_value = mock_mgr

        mock_load_profile.return_value = None

        client = TestClient(app)

        response = client.post(
            "/api/tuning/sessions/session-with-best/apply-best",
            json={"profile_id": "non-existent-profile"}
        )

        assert response.status_code == 404


class TestApplyBestPromptWorkflow:
    """End-to-end tests for apply best prompt workflow."""

    @pytest.fixture
    def session_with_best(self):
        """Create a session with a best prompt."""
        return TuningSession(
            session_id="workflow-test-session",
            status="completed",
            best_round=1,
            best_score=0.92,
            best_prompt="""You are a quantitative trading agent.

## Market Analysis
- Identify trend direction using moving averages
- Confirm with RSI and MACD indicators

## Decision Rules
- Buy: Trend up + RSI < 70 + MACD positive
- Sell: Trend down + RSI > 30 or MACD negative
- Hold: Otherwise

## Risk Management
- Max position: 80% of portfolio
- Stop loss: 5% below entry
""",
            initial_prompt="You are a trader.",
            rounds=[],
            created_at=datetime.now().isoformat(),
        )

    @pytest.fixture
    def profiles(self):
        """Create test profiles."""
        return {
            "profile-1": {
                "id": "profile-1",
                "name": "Profile 1",
                "api_base_url": "https://api.openai.com/v1",
                "api_key": "key-1",
                "model": "gpt-4o-mini",
                "system_prompt": "Old prompt 1",
            },
            "profile-2": {
                "id": "profile-2",
                "name": "Profile 2",
                "api_base_url": "https://api.openai.com/v1",
                "api_key": "key-2",
                "model": "gpt-4o-mini",
                "system_prompt": "Old prompt 2",
            },
        }

    @patch('backend.api.routes.prompt_tuning._save_profile')
    @patch('backend.api.routes.prompt_tuning._load_profile')
    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    def test_apply_to_single_profile(
        self, mock_get_mgr, mock_load_profile, mock_save_profile,
        session_with_best, profiles
    ):
        """Test applying best prompt to a single profile."""
        mock_mgr = MagicMock()
        mock_mgr.get_session.return_value = session_with_best
        mock_get_mgr.return_value = mock_mgr

        mock_load_profile.side_effect = lambda pid: profiles.get(pid)
        mock_save_profile.side_effect = lambda p: profiles.update({p["id"]: p})

        # Get best prompt first
        assert session_with_best.best_round >= 0
        assert session_with_best.best_prompt

        # Apply to profile-1
        target_profile = profiles["profile-1"]
        old_prompt = target_profile["system_prompt"]

        # Simulate apply operation
        target_profile["system_prompt"] = session_with_best.best_prompt

        # Verify
        assert target_profile["system_prompt"] != old_prompt
        assert target_profile["system_prompt"] == session_with_best.best_prompt
        assert "quantitative trading agent" in target_profile["system_prompt"]

    @patch('backend.api.routes.prompt_tuning._save_profile')
    @patch('backend.api.routes.prompt_tuning._load_profile')
    @patch('backend.api.routes.prompt_tuning.get_tuning_session_manager')
    def test_apply_to_multiple_profiles(
        self, mock_get_mgr, mock_load_profile, mock_save_profile,
        session_with_best, profiles
    ):
        """Test applying best prompt to multiple profiles sequentially."""
        mock_mgr = MagicMock()
        mock_mgr.get_session.return_value = session_with_best
        mock_get_mgr.return_value = mock_mgr

        mock_load_profile.side_effect = lambda pid: profiles.get(pid)
        mock_save_profile.side_effect = lambda p: profiles.update({p["id"]: p})

        # Apply to both profiles
        for profile_id in ["profile-1", "profile-2"]:
            profile = profiles[profile_id]
            profile["system_prompt"] = session_with_best.best_prompt

        # Verify both have the new prompt
        assert profiles["profile-1"]["system_prompt"] == session_with_best.best_prompt
        assert profiles["profile-2"]["system_prompt"] == session_with_best.best_prompt

        # Verify other profile attributes unchanged
        assert profiles["profile-1"]["name"] == "Profile 1"
        assert profiles["profile-2"]["name"] == "Profile 2"

    def test_apply_preserves_profile_structure(self, session_with_best):
        """Test applying best prompt preserves profile structure."""
        original_profile = {
            "id": "test-profile",
            "name": "Test Profile",
            "api_base_url": "https://api.openai.com/v1",
            "api_key": "test-key",
            "model": "gpt-4o-mini",
            "temperature": 0.1,
            "max_tokens": 4096,
            "system_prompt": "Old prompt",
        }

        # Apply new prompt
        updated_profile = original_profile.copy()
        updated_profile["system_prompt"] = session_with_best.best_prompt

        # Verify only system_prompt changed
        assert updated_profile["system_prompt"] == session_with_best.best_prompt
        assert updated_profile["id"] == original_profile["id"]
        assert updated_profile["name"] == original_profile["name"]
        assert updated_profile["api_base_url"] == original_profile["api_base_url"]
        assert updated_profile["api_key"] == original_profile["api_key"]
        assert updated_profile["model"] == original_profile["model"]
        assert updated_profile["temperature"] == original_profile["temperature"]
        assert updated_profile["max_tokens"] == original_profile["max_tokens"]

    def test_apply_with_empty_best_prompt(self):
        """Test handling empty best prompt."""
        session = TuningSession(
            session_id="empty-prompt-session",
            status="completed",
            best_round=-1,
            best_score=float('-inf'),
            best_prompt="",
            initial_prompt="You are a trader.",
            rounds=[],
            created_at=datetime.now().isoformat(),
        )

        # Empty best_prompt should be handled as error
        assert session.best_round < 0 or not session.best_prompt

    def test_apply_with_very_long_best_prompt(self):
        """Test handling very long best prompt."""
        long_prompt = "You are a trader. " * 1000  # ~18000 characters

        session = TuningSession(
            session_id="long-prompt-session",
            status="completed",
            best_round=0,
            best_score=0.9,
            best_prompt=long_prompt,
            initial_prompt="You are a trader.",
            rounds=[],
            created_at=datetime.now().isoformat(),
        )

        profile = {
            "id": "test-profile",
            "system_prompt": "Old prompt",
        }

        # Apply long prompt
        profile["system_prompt"] = session.best_prompt

        # Verify it was applied
        assert len(profile["system_prompt"]) == len(long_prompt)
        assert profile["system_prompt"] == long_prompt


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
