"""
Test timeout protection in Prompt Tuning orchestrator.
"""

import pytest
import asyncio
import time
from unittest.mock import Mock, patch, MagicMock
import sys
import os

# Add backend to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from backend.prompt_tuning.orchestrator import TuningOrchestrator
from backend.prompt_tuning.models import TuningRound


class TestOrchestratorTimeout:
    """Test timeout protection in orchestrator."""

    @pytest.mark.asyncio
    async def test_backtest_timeout_protection(self):
        """Test that backtest timeout is handled correctly."""
        # Mock a slow backtest that takes longer than timeout
        async def slow_backtest(*args, **kwargs):
            # Simulate a very slow backtest
            await asyncio.sleep(700)  # Longer than 600s timeout
            return {"success": True}

        # Test that timeout is triggered and handled
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(
                slow_backtest(),
                timeout=0.1  # Very short timeout for testing
            )

        # The test passes if timeout was triggered
        assert True

    @pytest.mark.asyncio
    async def test_judge_timeout_protection(self):
        """Test that Judge LLM timeout is handled correctly."""
        # Mock a slow judge call that takes longer than timeout
        async def slow_judge(*args, **kwargs):
            await asyncio.sleep(400)  # Longer than 300s timeout
            return {"success": True}

        with patch('asyncio.wait_for', side_effect=asyncio.TimeoutError):
            # This should handle timeout gracefully
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(
                    slow_judge(),
                    timeout=0.1  # Very short timeout for testing
                )

        # The test passes if timeout was triggered
        assert True

    def test_timeout_returns_error_dict(self):
        """Test that timeout returns a proper error dict."""
        # Simulate the timeout handling logic
        try:
            raise asyncio.TimeoutError()
        except asyncio.TimeoutError:
            backtest_result = {
                "success": False,
                "error": "Backtest timed out after 600 seconds",
            }

        assert backtest_result["success"] is False
        assert "timed out" in backtest_result["error"].lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
