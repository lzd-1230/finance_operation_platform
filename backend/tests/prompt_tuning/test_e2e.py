"""
End-to-end tests for Prompt Tuning flow.

These tests simulate the complete tuning workflow without external dependencies,
using mocks for LLM calls and backtest execution.
"""

import pytest
import sys
import os
import asyncio
import json
import numpy as np
from unittest.mock import patch, MagicMock, AsyncMock, call
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

# Add project root to sys.path (go up 4 levels from test file)
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from fastapi.testclient import TestClient
from fastapi import FastAPI, BackgroundTasks

# Import models and components
from backend.prompt_tuning.models import (
    TuningRequest,
    TuningSession,
    TuningRound,
    BacktestCaseResult,
    TestCase,
    JudgeLLMConfig,
    ScoringWeights,
)
from backend.prompt_tuning.orchestrator import TuningOrchestrator
from backend.prompt_tuning.session_manager import TuningSessionManager
from backend.prompt_tuning.state_manager import TuningStateManager


# --- Fixtures ---


@pytest.fixture
def temp_state_dir(tmp_path):
    """Create temporary state directory for testing."""
    return tmp_path


@pytest.fixture
def mock_backtest_profile():
    """Mock backtest profile for testing."""
    return {
        "id": "test-backtest-profile",
        "name": "Test Backtest Profile",
        "api_base_url": "https://api.openai.com/v1",
        "api_key": "test-key",
        "model": "gpt-4o-mini",
        "temperature": 0.1,
        "system_prompt": "You are a quantitative trader.",
    }


@pytest.fixture
def mock_judge_config():
    """Mock judge LLM config."""
    return {
        "profile_id": "judge-profile",
        "api_base_url": "https://api.openai.com/v1",
        "api_key": "judge-key",
        "model": "gpt-4o-mini",
        "temperature": 0.3,
        "use_function_call": False,  # Use call_judge instead of call_with_tools
    }


@pytest.fixture
def test_session(temp_state_dir):
    """Create a test tuning session."""
    return TuningSession(
        session_id="e2e-test-session",
        status="pending",
        config={
            "test_cases": [
                {
                    "stock_code": "600019",
                    "start_date": "2024-01-01",
                    "end_date": "2024-03-31",
                }
            ],
            "max_rounds": 2,
            "seq_length": 10,
            "initial_balance": 100000,
            "scoring_weights": {
                "w_excess_return": 0.5,
                "w_absolute_return": 0.3,
                "w_max_drawdown": 0.2,
            },
        },
        rounds=[],
        initial_prompt="You are a trader.",
        created_at=datetime.now().isoformat(),
        updated_at=datetime.now().isoformat(),
    )


@pytest.fixture
def mock_backtest_result():
    """Mock backtest result."""
    return {
        "status": "success",  # Added missing status field
        "success": True,
        "metrics": {
            "total_return": 0.12,
            "baseline_return": 0.08,
            "max_drawdown": -0.10,
            "sharpe_ratio": 1.5,
        },
        "total_return": 0.12,
        "buy_and_hold_return": 0.08,
        "max_drawdown": -0.10,
        "results": [
            {
                "date": "2024-01-02",
                "action": 0.5,
                "balance": 100000,
                "stock_owned": 100,
                "asset": 110000,
                "baseline_asset": 108000,
            }
        ],
        "step_io_index": {},
        "detailed_metrics": {},
    }


# --- Orchestrator End-to-End Tests ---


class TestOrchestratorE2E:
    """End-to-end tests for TuningOrchestrator."""

    @pytest.mark.asyncio
    async def test_full_tuning_flow_with_mocks(
        self,
        test_session,
        mock_backtest_profile,
        mock_judge_config,
        mock_backtest_result,
        temp_state_dir,
    ):
        """Test complete tuning flow with mocked backtest and judge."""
        # Patch state manager to use temp directory
        with (
            patch(
                "backend.prompt_tuning.orchestrator.get_tuning_state_manager"
            ) as mock_state_mgr,
            patch(
                "backend.prompt_tuning.state_manager._get_tuning_state_dir",
                return_value=temp_state_dir,
            ),
        ):
            state_mgr = TuningStateManager()
            mock_state_mgr.return_value = state_mgr

            # Mock Event Bus (new SSE implementation)
            with patch(
                "backend.prompt_tuning.orchestrator.get_event_bus"
            ) as mock_get_event_bus:
                mock_event_bus = MagicMock()
                mock_event_bus.publish = MagicMock()
                mock_get_event_bus.return_value = mock_event_bus

                # Mock session manager
                with patch(
                    "backend.prompt_tuning.orchestrator.get_tuning_session_manager"
                ) as mock_session_mgr:
                    mock_mgr = MagicMock()
                    mock_mgr.is_cancelled.return_value = False
                    mock_mgr.broadcast = AsyncMock()
                    mock_session_mgr.return_value = mock_mgr

                    # Mock backtest execution
                    with patch(
                        "backend.prompt_tuning.orchestrator.create_backtest_env"
                    ) as mock_create_env:
                        mock_env = MagicMock()
                        mock_env.dates = ["2024-01-01", "2024-01-02"]
                        mock_env.seq_length = 10
                        mock_create_env.return_value = mock_env

                        # Mock LLM agent
                        with patch(
                            "backend.prompt_tuning.orchestrator.LLMAgent"
                        ) as mock_agent_cls:
                            mock_agent = MagicMock()
                            mock_agent.get_action_history.return_value = []
                            mock_agent_cls.return_value = mock_agent

                            # Mock backtest runner (from api.routes.backtest)
                            with patch(
                                "api.routes.backtest.run_backtest_with_env"
                            ) as mock_run_backtest:
                                mock_run_backtest.return_value = mock_backtest_result

                                # Mock judge client
                                with patch(
                                    "backend.prompt_tuning.orchestrator.JudgeLLMClient"
                                ) as mock_judge_cls:
                                    mock_judge = MagicMock()
                                    mock_judge.use_function_call = False  # Use call_judge
                                    mock_judge.call_judge.return_value = {
                                        "new_prompt": "Optimized: You are a trader. Focus on trend following.",
                                        "analysis": "Improved trend detection",
                                    }
                                    mock_judge_cls.return_value = mock_judge

                                    # Run orchestrator
                                    orchestrator = TuningOrchestrator(
                                        session=test_session,
                                        backtest_profile=mock_backtest_profile,
                                        judge_config=mock_judge_config,
                                        progress_callback=None,
                                    )

                                    await orchestrator.run()

                                    # Verify session completed
                                    assert test_session.status == "completed"
                                    assert (
                                        test_session.best_round == 0
                                    )  # First round should be best
                                    assert len(test_session.rounds) == 2  # 2 rounds

                                    # Verify rounds have correct data
                                    for idx, round_data in enumerate(test_session.rounds):
                                        assert round_data.round_number == idx
                                        # Round status might be "completed" or "judging" (last round)
                                        assert round_data.status in ["completed", "judging"]
                                        assert len(round_data.backtest_results) == 1
                                        assert (
                                            round_data.backtest_results[0].status == "completed"
                                        )

                                    # Verify judge was called (once between rounds)
                                    assert mock_judge.call_judge.call_count == 1

                                    # Verify Event Bus publish was called (instead of broadcast)
                                    mock_event_bus.publish.assert_called()

    @pytest.mark.asyncio
    async def test_tuning_cancellation(
        self, test_session, mock_backtest_profile, mock_judge_config, temp_state_dir
    ):
        """Test tuning session cancellation."""
        with (
            patch(
                "backend.prompt_tuning.orchestrator.get_tuning_state_manager"
            ) as mock_state_mgr,
            patch(
                "backend.prompt_tuning.state_manager._get_tuning_state_dir",
                return_value=temp_state_dir,
            ),
        ):
            state_mgr = TuningStateManager()
            mock_state_mgr.return_value = state_mgr

            with patch(
                "backend.prompt_tuning.orchestrator.get_tuning_session_manager"
            ) as mock_session_mgr:
                # Make is_cancelled always return True
                mock_mgr = MagicMock()
                mock_mgr.is_cancelled.return_value = True  # Always cancelled
                mock_mgr.broadcast = AsyncMock()
                mock_session_mgr.return_value = mock_mgr

                with patch("backend.prompt_tuning.orchestrator.create_backtest_env"):
                    with patch("backend.prompt_tuning.orchestrator.LLMAgent"):
                        with patch("api.routes.backtest.run_backtest_with_env"):
                            with patch(
                                "backend.prompt_tuning.orchestrator.JudgeLLMClient"
                            ):
                                orchestrator = TuningOrchestrator(
                                    session=test_session,
                                    backtest_profile=mock_backtest_profile,
                                    judge_config=mock_judge_config,
                                )

                                await orchestrator.run()

                                # Verify session was cancelled
                                assert test_session.status == "cancelled"

    @pytest.mark.asyncio
    async def test_tuning_with_judge_failure(
        self,
        test_session,
        mock_backtest_profile,
        mock_judge_config,
        mock_backtest_result,
        temp_state_dir,
    ):
        """Test tuning continues when judge fails."""
        with (
            patch(
                "backend.prompt_tuning.orchestrator.get_tuning_state_manager"
            ) as mock_state_mgr,
            patch(
                "backend.prompt_tuning.state_manager._get_tuning_state_dir",
                return_value=temp_state_dir,
            ),
        ):
            state_mgr = TuningStateManager()
            mock_state_mgr.return_value = state_mgr

            # Mock Event Bus (new SSE implementation)
            with patch(
                "backend.prompt_tuning.orchestrator.get_event_bus"
            ) as mock_get_event_bus:
                mock_event_bus = MagicMock()
                mock_event_bus.publish = MagicMock()
                mock_get_event_bus.return_value = mock_event_bus

                with patch(
                    "backend.prompt_tuning.orchestrator.get_tuning_session_manager"
                ) as mock_session_mgr:
                    mock_mgr = MagicMock()
                    mock_mgr.is_cancelled.return_value = False
                    mock_mgr.broadcast = AsyncMock()
                    mock_session_mgr.return_value = mock_mgr

                    with patch(
                        "backend.prompt_tuning.orchestrator.create_backtest_env"
                    ) as mock_create_env:
                        mock_env = MagicMock()
                        mock_env.dates = ["2024-01-01", "2024-01-02"]
                        mock_env.seq_length = 10
                        mock_create_env.return_value = mock_env

                        with patch(
                            "backend.prompt_tuning.orchestrator.LLMAgent"
                        ) as mock_agent_cls:
                            mock_agent = MagicMock()
                            mock_agent.get_action_history.return_value = []
                            mock_agent_cls.return_value = mock_agent

                            with patch(
                                "api.routes.backtest.run_backtest_with_env"
                            ) as mock_run_backtest:
                                mock_run_backtest.return_value = mock_backtest_result

                                # Judge fails on first call
                                with patch(
                                    "backend.prompt_tuning.orchestrator.JudgeLLMClient"
                                ) as mock_judge_cls:
                                    mock_judge = MagicMock()
                                    mock_judge.use_function_call = False  # Use call_judge
                                    mock_judge.call_judge.return_value = {
                                        "new_prompt": "",  # Empty prompt indicates failure
                                        "analysis": "Judge LLM error: API timeout",
                                    }
                                    mock_judge_cls.return_value = mock_judge

                                    orchestrator = TuningOrchestrator(
                                        session=test_session,
                                        backtest_profile=mock_backtest_profile,
                                        judge_config=mock_judge_config,
                                    )

                                    await orchestrator.run()

                                    # Verify session completed despite judge failure
                                    assert test_session.status == "completed"
                                    assert len(test_session.rounds) == 2

                                    # Verify error message was published to Event Bus
                                    error_calls = [
                                        c
                                        for c in mock_event_bus.publish.call_args_list
                                        if c[0][1] == "error"
                                    ]
                                    assert len(error_calls) > 0

    @pytest.mark.asyncio
    async def test_tuning_with_backtest_failure(
        self, test_session, mock_backtest_profile, mock_judge_config, temp_state_dir
    ):
        """Test tuning handles backtest failure gracefully."""
        with (
            patch(
                "backend.prompt_tuning.orchestrator.get_tuning_state_manager"
            ) as mock_state_mgr,
            patch(
                "backend.prompt_tuning.state_manager._get_tuning_state_dir",
                return_value=temp_state_dir,
            ),
        ):
            state_mgr = TuningStateManager()
            mock_state_mgr.return_value = state_mgr

            with patch(
                "backend.prompt_tuning.orchestrator.get_tuning_session_manager"
            ) as mock_session_mgr:
                mock_mgr = MagicMock()
                mock_mgr.is_cancelled.return_value = False
                mock_mgr.broadcast = AsyncMock()
                mock_session_mgr.return_value = mock_mgr

                with patch(
                    "backend.prompt_tuning.orchestrator.create_backtest_env"
                ) as mock_create_env:
                    mock_env = MagicMock()
                    mock_env.dates = ["2024-01-01", "2024-01-02"]
                    mock_env.seq_length = 10
                    mock_create_env.return_value = mock_env

                    with patch("backend.prompt_tuning.orchestrator.LLMAgent"):
                        # Backtest fails - put mock at the right level
                        with patch(
                            "api.routes.backtest.run_backtest_with_env"
                        ) as mock_run_backtest:
                            mock_run_backtest.return_value = {
                                "status": "failed",
                                "error": "Insufficient data",
                            }

                            with patch(
                                "backend.prompt_tuning.orchestrator.JudgeLLMClient"
                            ):
                                orchestrator = TuningOrchestrator(
                                    session=test_session,
                                    backtest_profile=mock_backtest_profile,
                                    judge_config=mock_judge_config,
                                )

                                await orchestrator.run()

                                # Verify session completed (with failed backtest)
                                assert test_session.status == "completed"

                                # Verify backtest result shows failure
                                first_round = test_session.rounds[0]
                                assert (
                                    first_round.backtest_results[0].status == "failed"
                                )
                                # Error message may be processed by orchestrator
                                assert first_round.backtest_results[0].error is not None


class TestStatePersistenceE2E:
    """End-to-end tests for state persistence."""

    def test_session_save_load_cycle(self, test_session, temp_state_dir):
        """Test saving and loading session from disk."""
        with patch(
            "backend.prompt_tuning.state_manager._get_tuning_state_dir",
            return_value=temp_state_dir,
        ):
            state_mgr = TuningStateManager()

            # Save session
            result = state_mgr.save_session(test_session)
            assert result is True

            # Load session
            loaded = state_mgr.load_session("e2e-test-session")
            assert loaded is not None
            assert loaded.session_id == test_session.session_id
            assert loaded.config == test_session.config
            assert loaded.initial_prompt == test_session.initial_prompt

    def test_session_list(self, temp_state_dir):
        """Test listing all sessions."""
        with patch(
            "backend.prompt_tuning.state_manager._get_tuning_state_dir",
            return_value=temp_state_dir,
        ):
            state_mgr = TuningStateManager()

            # Create multiple sessions
            for i in range(3):
                session = TuningSession(
                    session_id=f"list-test-{i}",
                    status="completed",
                    config={"max_rounds": 2},
                    created_at=datetime.now().isoformat(),
                )
                state_mgr.save_session(session)

            # List sessions
            sessions = state_mgr.list_sessions()
            assert len(sessions) >= 3

            # Find our test sessions
            test_sessions = [
                s for s in sessions if s.session_id.startswith("list-test-")
            ]
            assert len(test_sessions) == 3

    def test_session_delete(self, temp_state_dir):
        """Test deleting session."""
        with patch(
            "backend.prompt_tuning.state_manager._get_tuning_state_dir",
            return_value=temp_state_dir,
        ):
            state_mgr = TuningStateManager()

            # Save and then delete
            session = TuningSession(
                session_id="delete-test",
                status="completed",
                config={},
            )
            state_mgr.save_session(session)

            # Verify it exists
            loaded = state_mgr.load_session("delete-test")
            assert loaded is not None

            # Delete
            result = state_mgr.delete_session("delete-test")
            assert result is True

            # Verify it's gone
            loaded = state_mgr.load_session("delete-test")
            assert loaded is None


class TestSessionManagerE2E:
    """End-to-end tests for session manager."""

    @pytest.mark.asyncio
    async def test_full_session_lifecycle(self):
        """Test complete session lifecycle in manager."""
        mgr = TuningSessionManager()

        # Create session
        session = TuningSession(
            session_id="lifecycle-test",
            status="pending",
            config={"max_rounds": 2},
        )

        # Set session
        mgr.set_session(session)
        assert mgr.get_session("lifecycle-test") is not None

        # Update status
        session.status = "running"
        mgr.set_session(session)
        assert mgr.get_session("lifecycle-test").status == "running"

        # Register a mock alive task for zombie detection
        mock_task = MagicMock()
        mock_task.done.return_value = False
        mgr._running_tasks["lifecycle-test"] = mock_task

        # Verify running session detection
        assert mgr.has_running_session() is True
        assert mgr.get_running_session_id() == "lifecycle-test"

        # Complete session
        session.status = "completed"
        mgr.set_session(session)
        assert mgr.has_running_session() is False

        # Cancel handling
        mgr.request_cancel("lifecycle-test")
        assert mgr.is_cancelled("lifecycle-test") is True

        mgr.clear_cancel("lifecycle-test")
        assert mgr.is_cancelled("lifecycle-test") is False

        # Remove session
        mgr.remove_session("lifecycle-test")
        assert mgr.get_session("lifecycle-test") is None

    @pytest.mark.asyncio
    async def test_websocket_lifecycle(self):
        """Test WebSocket connection lifecycle.

        Note: broadcast() is now deprecated (no-op) - SSE uses Event Bus instead.
        This test verifies WebSocket add/remove still work for backward compatibility.
        """
        mgr = TuningSessionManager()

        # Create mock WebSocket
        mock_ws = MagicMock()
        mock_ws.send_json = AsyncMock()

        # Add WebSocket
        await mgr.add_websocket("ws-test", mock_ws)
        assert "ws-test" in mgr._websockets

        # Broadcast message (deprecated - now a no-op, uses Event Bus instead)
        await mgr.broadcast("ws-test", {"type": "test"})
        # Note: broadcast is now a no-op, so send_json is NOT called

        # Remove WebSocket
        await mgr.remove_websocket("ws-test", mock_ws)
        assert mock_ws not in mgr._websockets.get("ws-test", [])


# --- Helper Tests ---


class TestScoringIntegration:
    """Tests for scoring integration in orchestrator."""

    def test_composite_score_calculation(self):
        """Test composite score is calculated correctly."""
        from backend.prompt_tuning.scoring import compute_composite_score

        metrics = {
            "total_return": 0.12,
            "baseline_return": 0.08,
            "max_drawdown": -0.10,
        }

        weights = ScoringWeights(
            w_excess_return=0.5,
            w_absolute_return=0.3,
            w_max_drawdown=0.2,
        )

        score = compute_composite_score(metrics, metrics["baseline_return"], weights)

        # Score should be positive (excess return contributes)
        assert score > 0

    def test_round_averages_calculation(self):
        """Test round average scores calculation."""
        from backend.prompt_tuning.scoring import compute_round_averages
        from backend.prompt_tuning.models import BacktestCaseResult

        results = [
            BacktestCaseResult(
                test_case={"stock_code": "600019"},
                status="completed",
                composite_score=0.75,
                total_return=0.12,
                buy_and_hold_return=0.08,
                excess_return=0.04,
                max_drawdown=-0.10,
            ),
            BacktestCaseResult(
                test_case={"stock_code": "000001"},
                status="completed",
                composite_score=0.65,
                total_return=0.08,
                buy_and_hold_return=0.05,
                excess_return=0.03,
                max_drawdown=-0.08,
            ),
        ]

        averages = compute_round_averages(results)

        assert averages["avg_composite_score"] == 0.7
        assert averages["avg_excess_return"] == 0.035
        assert averages["avg_absolute_return"] == 0.10
        assert averages["avg_max_drawdown"] == -0.09


class TestScoreSerialization:
    """Tests for score JSON serialization with edge cases."""

    def test_composite_score_with_inf_boundary(self):
        """Verify composite_score handles -inf properly (from default best_score)."""
        from backend.prompt_tuning.scoring import compute_composite_score
        from backend.prompt_tuning.models import ScoringWeights

        metrics = {
            "total_return": 0.05,
            "baseline_return": 0.08,
            "max_drawdown": -0.10,
        }

        weights = ScoringWeights(
            w_excess_return=0.5,
            w_absolute_return=0.3,
            w_max_drawdown=0.2,
        )

        score = compute_composite_score(metrics, metrics["baseline_return"], weights)

        # Score should be a finite number (not -inf)
        assert not np.isinf(score)
        assert not np.isnan(score)

        # Should be JSON serializable
        import json

        json_str = json.dumps({"score": score})
        assert json_str is not None

    def test_session_to_dict_with_negative_inf_score(self):
        """Verify TuningSession.to_dict handles -inf best_score."""
        session = TuningSession(
            session_id="test-inf-session",
            status="pending",
            best_score=float("-inf"),  # Default value
            best_round=-1,
        )

        # to_dict should convert -inf to a JSON-serializable value
        result = session.to_dict()

        # Verify the result can be JSON serialized
        import json

        json_str = json.dumps(result)
        assert json_str is not None

        # Load and verify
        loaded = json.loads(json_str)
        assert loaded["session_id"] == "test-inf-session"
        # -inf might be converted to None or a special string
        assert loaded["best_score"] is None or loaded["best_score"] == "-Infinity"

    def test_backtest_case_result_to_dict_with_negative_score(self):
        """Verify BacktestCaseResult handles negative scores."""
        result = BacktestCaseResult(
            test_case={"stock_code": "600019"},
            status="completed",
            total_return=-0.15,  # Negative return
            buy_and_hold_return=0.08,
            excess_return=-0.23,
            max_drawdown=-0.30,
            composite_score=-1.5,  # Very negative score
        )

        d = result.to_dict()

        # Should be JSON serializable
        import json

        json_str = json.dumps(d)
        assert json_str is not None

        # Load and verify
        loaded = json.loads(json_str)
        assert loaded["composite_score"] == -1.5

    def test_round_averages_with_negative_scores(self):
        """Test round averages with negative composite scores."""
        from backend.prompt_tuning.scoring import compute_round_averages

        results = [
            BacktestCaseResult(
                test_case={"stock_code": "600019"},
                status="completed",
                composite_score=-0.5,
                total_return=-0.10,
                buy_and_hold_return=0.08,
                excess_return=-0.18,
                max_drawdown=-0.25,
            ),
            BacktestCaseResult(
                test_case={"stock_code": "000001"},
                status="completed",
                composite_score=-0.3,
                total_return=-0.05,
                buy_and_hold_return=0.06,
                excess_return=-0.11,
                max_drawdown=-0.15,
            ),
        ]

        averages = compute_round_averages(results)

        # Should be JSON serializable
        import json

        json_str = json.dumps(averages)
        assert json_str is not None

        # Verify values
        assert averages["avg_composite_score"] == -0.4
        assert averages["avg_excess_return"] == -0.145


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
