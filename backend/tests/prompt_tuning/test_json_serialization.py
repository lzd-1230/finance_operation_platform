"""
Test JSON serialization for TuningSession to ensure -inf values are handled.

Tests the fix for: ValueError: Out of range float values are not JSON compliant: -inf
"""

import json
import pytest
import sys
import os

# 添加项目根目录到 sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from backend.prompt_tuning.models import TuningSession


class TestJSONSerialization:
    """Tests for JSON serialization of TuningSession."""

    def test_to_dict_converts_negative_inf_to_none(self):
        """Test that to_dict converts -inf to None for JSON serialization."""
        session = TuningSession(
            session_id="test123",
            status="pending",
            best_score=float('-inf'),  # Default value
            best_round=-1,
        )

        d = session.to_dict()
        assert d["best_score"] is None, "best_score with -inf should be converted to None"

    def test_to_summary_dict_converts_negative_inf_to_none(self):
        """Test that to_summary_dict converts -inf to None for JSON serialization."""
        session = TuningSession(
            session_id="test123",
            status="pending",
            best_score=float('-inf'),
            config={"max_rounds": 5, "test_cases": []},
        )

        summary = session.to_summary_dict()
        assert summary["best_score"] is None, "summary best_score with -inf should be None"

    def test_to_dict_json_serializable(self):
        """Test that to_dict output is JSON serializable."""
        session = TuningSession(
            session_id="test123",
            status="pending",
            best_score=float('-inf'),
            best_round=-1,
        )

        d = session.to_dict()
        # Should not raise ValueError
        json_str = json.dumps(d)
        assert json_str is not None

        # Verify the JSON contains null for best_score
        parsed = json.loads(json_str)
        assert parsed["best_score"] is None

    def test_to_summary_dict_json_serializable(self):
        """Test that to_summary_dict output is JSON serializable (API endpoint use case)."""
        session = TuningSession(
            session_id="test123",
            status="pending",
            best_score=float('-inf'),
            config={"max_rounds": 5, "test_cases": []},
        )

        summary = session.to_summary_dict()
        # This is what the API endpoint does
        json_str = json.dumps(summary)
        assert json_str is not None

        parsed = json.loads(json_str)
        assert parsed["best_score"] is None

    def test_from_dict_with_none_best_score(self):
        """Test that from_dict handles None best_score correctly."""
        data = {
            "session_id": "xyz789",
            "status": "pending",
            "config": {"max_rounds": 3},
            "rounds": [],
            "current_round": 0,
            "best_round": -1,
            "best_score": None,  # None should be converted to -inf
            "best_prompt": "",
            "initial_prompt": "",
            "progress_detail": "",
            "overall_progress_percent": 0.0,
            "error_message": "",
            "created_at": "2024-01-01T10:00:00",
            "updated_at": "2024-01-01T12:00:00",
        }

        session = TuningSession.from_dict(data)

        # None should be converted to -inf internally
        assert session.best_score == float('-inf')

        # And to_dict should convert it back to None
        d = session.to_dict()
        assert d["best_score"] is None

    def test_normal_best_score_unchanged(self):
        """Test that normal best_score values are preserved."""
        session = TuningSession(
            session_id="test123",
            status="completed",
            best_score=0.35,
            best_round=2,
        )

        d = session.to_dict()
        assert d["best_score"] == 0.35

        summary = session.to_summary_dict()
        assert summary["best_score"] == 0.35

    def test_negative_best_score_unchanged(self):
        """Test that negative (but not -inf) best_score values are preserved."""
        session = TuningSession(
            session_id="test123",
            status="completed",
            best_score=-0.15,
            best_round=1,
        )

        d = session.to_dict()
        assert d["best_score"] == -0.15

    def test_round_trip_serialization(self):
        """Test round-trip: session -> dict -> session -> dict."""
        original = TuningSession(
            session_id="roundtrip123",
            status="pending",
            best_score=float('-inf'),
            best_round=-1,
        )

        # First conversion
        d1 = original.to_dict()
        assert d1["best_score"] is None

        # Reconstruct from dict
        reconstructed = TuningSession.from_dict(d1)

        # Second conversion should also work
        d2 = reconstructed.to_dict()
        assert d2["best_score"] is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
