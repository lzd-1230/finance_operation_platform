"""
Unit tests for Prompt Tuning models.
"""

import pytest
from datetime import datetime
import sys
import os

# 添加项目根目录到 sys.path (tests/prompt_tuning -> backend/tests -> backend -> project_root)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from backend.prompt_tuning.models import (
    TestCase,
    JudgeLLMConfig,
    ScoringWeights,
    DetailCaptureConfig,
    TuningRequest,
    BacktestCaseResult,
    TuningRound,
    TuningSession,
)


class TestTestCase:
    """Tests for TestCase Pydantic model."""

    def test_valid_case(self):
        """Test creating a valid test case."""
        tc = TestCase(
            stock_code="600019",
            start_date="2024-01-01",
            end_date="2024-06-30",
            label="牛市"
        )

        assert tc.stock_code == "600019"
        assert tc.start_date == "2024-01-01"
        assert tc.end_date == "2024-06-30"
        assert tc.label == "牛市"

    def test_empty_label(self):
        """Test that empty label is allowed."""
        tc = TestCase(
            stock_code="000001",
            start_date="2024-01-01",
            end_date="2024-12-31"
        )

        assert tc.label == ""

    def test_to_dict(self):
        """Test converting to dict."""
        tc = TestCase(
            stock_code="600019",
            start_date="2024-01-01",
            end_date="2024-06-30",
            label="测试"
        )

        d = tc.model_dump()
        assert d["stock_code"] == "600019"
        assert d["start_date"] == "2024-01-01"
        assert d["end_date"] == "2024-06-30"
        assert d["label"] == "测试"


class TestJudgeLLMConfig:
    """Tests for JudgeLLMConfig model."""

    def test_default_values(self):
        """Test default configuration values."""
        config = JudgeLLMConfig()

        assert config.profile_id is None
        assert config.api_base_url == ""
        assert config.api_key == ""
        assert config.model == "Qwen3-Coder-Next"
        assert config.temperature == 0.3
        assert config.max_tokens == 262144

    def test_with_profile(self):
        """Test configuration using existing profile."""
        config = JudgeLLMConfig(profile_id="abc123")

        assert config.profile_id == "abc123"
        assert config.api_base_url == ""  # Will use profile's setting

    def test_with_inline_config(self):
        """Test inline API configuration."""
        config = JudgeLLMConfig(
            api_base_url="https://api.openai.com/v1",
            api_key="sk-test123",
            model="gpt-4",
            temperature=0.5,
            max_tokens=16384
        )

        assert config.api_base_url == "https://api.openai.com/v1"
        assert config.api_key == "sk-test123"
        assert config.model == "gpt-4"
        assert config.temperature == 0.5
        assert config.max_tokens == 16384

    def test_temperature_bounds(self):
        """Test temperature validation."""
        with pytest.raises(ValueError):
            JudgeLLMConfig(temperature=-0.1)

        with pytest.raises(ValueError):
            JudgeLLMConfig(temperature=2.1)

    def test_max_tokens_bounds(self):
        """Test max_tokens validation."""
        with pytest.raises(ValueError):
            JudgeLLMConfig(max_tokens=100)

        with pytest.raises(ValueError):
            JudgeLLMConfig(max_tokens=300000)


class TestTuningRequest:
    """Tests for TuningRequest model."""

    def test_valid_request(self):
        """Test creating a valid tuning request."""
        request = TuningRequest(
            test_cases=[
                TestCase(stock_code="600019", start_date="2024-01-01", end_date="2024-06-30"),
            ],
            backtest_profile_id="profile123",
            max_rounds=5
        )

        assert len(request.test_cases) == 1
        assert request.backtest_profile_id == "profile123"
        assert request.max_rounds == 5
        assert request.case_parallelism == 4
        assert request.detail_capture.enabled is True
        assert request.detail_capture.capture_mode == "hybrid"
        assert request.detail_capture.persist_full_input_text is False
        assert request.detail_capture.persist_full_output_text is True

    def test_min_test_cases(self):
        """Test that at least one test case is required."""
        with pytest.raises(ValueError):
            TuningRequest(
                test_cases=[],
                backtest_profile_id="profile123"
            )

    def test_max_test_cases(self):
        """Test that at most 20 test cases are allowed."""
        with pytest.raises(ValueError):
            TuningRequest(
                test_cases=[
                    TestCase(stock_code=f"60000{i}", start_date="2024-01-01", end_date="2024-06-30")
                    for i in range(21)
                ],
                backtest_profile_id="profile123"
            )

    def test_max_rounds_bounds(self):
        """Test max_rounds validation."""
        with pytest.raises(ValueError):
            TuningRequest(
                test_cases=[TestCase(stock_code="600019", start_date="2024-01-01", end_date="2024-06-30")],
                backtest_profile_id="profile123",
                max_rounds=0
            )

        with pytest.raises(ValueError):
            TuningRequest(
                test_cases=[TestCase(stock_code="600019", start_date="2024-01-01", end_date="2024-06-30")],
                backtest_profile_id="profile123",
                max_rounds=101  # max is 100
            )

    def test_max_rounds_25_is_valid(self):
        """Test that max_rounds=25 is valid (was previously rejected due to le=20 limit)."""
        request = TuningRequest(
            test_cases=[TestCase(stock_code="600019", start_date="2024-01-01", end_date="2024-06-30")],
            backtest_profile_id="profile123",
            max_rounds=25
        )
        assert request.max_rounds == 25

    def test_case_parallelism_bounds(self):
        """Test case_parallelism validation."""
        with pytest.raises(ValueError):
            TuningRequest(
                test_cases=[TestCase(stock_code="600019", start_date="2024-01-01", end_date="2024-06-30")],
                backtest_profile_id="profile123",
                case_parallelism=0,
            )

        with pytest.raises(ValueError):
            TuningRequest(
                test_cases=[TestCase(stock_code="600019", start_date="2024-01-01", end_date="2024-06-30")],
                backtest_profile_id="profile123",
                case_parallelism=9,
            )


class TestBacktestCaseResult:
    """Tests for BacktestCaseResult dataclass."""

    def test_default_values(self):
        """Test default values for result."""
        result = BacktestCaseResult()

        assert result.status == "pending"
        assert result.metrics == {}
        assert result.total_return == 0.0
        assert result.buy_and_hold_return == 0.0
        assert result.excess_return == 0.0
        assert result.max_drawdown == 0.0
        assert result.composite_score == 0.0
        assert result.step_records == []
        assert result.step_io_index == {}
        assert result.detailed_metrics == {}
        assert result.prompt_snapshot == {}
        assert result.error is None

    def test_to_dict(self):
        """Test converting to dict."""
        result = BacktestCaseResult(
            test_case={"stock_code": "600019"},
            status="completed",
            metrics={"total_return": 15.0, "max_drawdown": 10.0},
            total_return=15.0,
            buy_and_hold_return=12.0,
            excess_return=3.0,
            max_drawdown=10.0,
            composite_score=0.5
        )

        d = result.to_dict()

        assert d["test_case"]["stock_code"] == "600019"
        assert d["status"] == "completed"
        assert d["metrics"]["total_return"] == 15.0
        assert d["composite_score"] == 0.5

    def test_from_dict(self):
        """Test creating from dict."""
        data = {
            "test_case": {"stock_code": "000001"},
            "status": "completed",
            "metrics": {"total_return": 10.0},
            "total_return": 10.0,
            "buy_and_hold_return": 8.0,
            "excess_return": 2.0,
            "max_drawdown": 5.0,
            "composite_score": 0.7,
            "step_records": [{"step": 0}],
            "step_io_index": {"first_underperform_step": 3},
            "detailed_metrics": {"steps_total": 10},
            "prompt_snapshot": {"sha256": "abc"},
            "error": None
        }

        result = BacktestCaseResult.from_dict(data)

        assert result.test_case["stock_code"] == "000001"
        assert result.status == "completed"
        assert result.composite_score == 0.7
        assert result.step_records[0]["step"] == 0
        assert result.step_io_index["first_underperform_step"] == 3


class TestTuningRound:
    """Tests for TuningRound dataclass."""

    def test_default_values(self):
        """Test default values for round."""
        round_state = TuningRound()

        assert round_state.round_number == 0
        assert round_state.system_prompt == ""
        assert round_state.backtest_results == []
        assert round_state.avg_composite_score == 0.0
        assert round_state.baseline_source == "fresh_backtest"
        assert round_state.baseline_prompt_hash == ""
        assert round_state.judge_case_analyses == []
        assert round_state.judge_tool_calls == []
        assert round_state.judge_final_tool_calls == []
        assert round_state.judge_strategy_baseline == {}
        assert round_state.judge_strategy_results == []
        assert round_state.judge_strategy_winner == {}
        assert round_state.judge_strategy_top2 == []
        assert round_state.candidate_pool_size == 0
        assert round_state.round_comparison_snapshot == {}
        assert round_state.status == "pending"

    def test_to_dict(self):
        """Test converting to dict."""
        round_state = TuningRound(
            round_number=1,
            system_prompt="You are a trader...",
            avg_composite_score=0.25,
            round_comparison_snapshot={"score_delta": 0.05},
            status="completed"
        )

        d = round_state.to_dict()

        assert d["round_number"] == 1
        assert d["system_prompt"] == "You are a trader..."
        assert d["avg_composite_score"] == 0.25
        assert d["baseline_source"] == "fresh_backtest"
        assert d["baseline_prompt_hash"] == ""
        assert d["judge_case_analyses"] == []
        assert d["judge_tool_calls"] == []
        assert d["judge_final_tool_calls"] == []
        assert d["judge_strategy_baseline"] == {}
        assert d["judge_strategy_results"] == []
        assert d["judge_strategy_winner"] == {}
        assert d["judge_strategy_top2"] == []
        assert d["candidate_pool_size"] == 0
        assert d["round_comparison_snapshot"]["score_delta"] == 0.05
        assert d["status"] == "completed"

    def test_from_dict_with_new_fields(self):
        data = {
            "round_number": 2,
            "system_prompt": "prompt",
            "judge_case_analyses": [{"case_index": 0, "status": "completed"}],
            "judge_tool_calls": [{"tool": "compare_with_best"}],
            "judge_final_tool_calls": [{"tool": "get_full_metrics"}],
            "judge_strategy_baseline": {"avg_composite_score": 0.3},
            "judge_strategy_results": [{"style_id": "disruptive", "status": "completed"}],
            "judge_strategy_winner": {"style_id": "disruptive"},
            "judge_strategy_top2": [{"style_id": "disruptive"}, {"style_id": "conservative"}],
            "candidate_pool_size": 8,
            "baseline_source": "reused",
            "baseline_prompt_hash": "abc",
            "status": "judging",
        }
        round_state = TuningRound.from_dict(data)
        assert round_state.round_number == 2
        assert round_state.judge_case_analyses[0]["case_index"] == 0
        assert round_state.judge_tool_calls[0]["tool"] == "compare_with_best"
        assert round_state.judge_final_tool_calls[0]["tool"] == "get_full_metrics"
        assert round_state.judge_strategy_baseline["avg_composite_score"] == 0.3
        assert round_state.judge_strategy_results[0]["style_id"] == "disruptive"
        assert round_state.judge_strategy_winner["style_id"] == "disruptive"
        assert round_state.judge_strategy_top2[1]["style_id"] == "conservative"
        assert round_state.candidate_pool_size == 8
        assert round_state.baseline_source == "reused"
        assert round_state.baseline_prompt_hash == "abc"


class TestDetailCaptureConfig:
    """Tests for detail capture config."""

    def test_default_values(self):
        cfg = DetailCaptureConfig()
        assert cfg.enabled is True
        assert cfg.capture_mode == "hybrid"
        assert cfg.persist_full_input_text is False
        assert cfg.persist_full_output_text is True
        assert cfg.prompt_max_chars == 2000
        assert cfg.reasoning_max_chars == 1000
        assert cfg.step_sample_interval == 1
        assert cfg.max_step_records == 500


class TestTuningSession:
    """Tests for TuningSession dataclass."""

    def test_default_values(self):
        """Test default values for session."""
        session = TuningSession()

        assert session.session_id == ""
        assert session.status == "pending"
        assert session.rounds == []
        assert session.current_round == 0
        assert session.best_round == -1
        assert session.best_score == float('-inf')
        assert session.no_improve_streak == 0
        assert session.carryover_seeds == []
        assert session.early_stop_reason == ""

    def test_to_dict(self):
        """Test converting to dict."""
        session = TuningSession(
            session_id="abc123",
            status="running",
            best_score=0.35,
            best_round=2,
            rounds=[
                TuningRound(round_number=0, avg_composite_score=0.2),
                TuningRound(round_number=1, avg_composite_score=0.25),
            ]
        )

        d = session.to_dict()

        assert d["session_id"] == "abc123"
        assert d["status"] == "running"
        assert d["best_score"] == 0.35
        assert d["best_round"] == 2
        assert len(d["rounds"]) == 2
        assert d["process_type"] == "subprocess"
        assert d["pid"] is None
        assert d["cancel_requested"] is False
        assert d["no_improve_streak"] == 0
        assert d["carryover_seeds"] == []
        assert d["early_stop_reason"] == ""

    def test_to_summary_dict(self):
        """Test converting to summary dict."""
        session = TuningSession(
            session_id="abc123",
            status="completed",
            best_score=0.35,
            best_round=2,
            config={"max_rounds": 5, "test_cases": [{}, {}]},
            created_at="2024-01-01T10:00:00",
            updated_at="2024-01-01T12:00:00",
            rounds=[]
        )

        summary = session.to_summary_dict()

        assert summary["session_id"] == "abc123"
        assert summary["status"] == "completed"
        assert summary["best_score"] == 0.35
        assert summary["total_rounds"] == 5
        assert summary["test_cases_count"] == 2
        assert summary["no_improve_streak"] == 0
        assert summary["early_stop_reason"] == ""

    def test_from_dict(self):
        """Test creating from dict."""
        data = {
            "session_id": "xyz789",
            "status": "completed",
            "config": {"max_rounds": 3},
            "rounds": [
                {"round_number": 0, "avg_composite_score": 0.1},
                {"round_number": 1, "avg_composite_score": 0.2},
            ],
            "current_round": 2,
            "best_round": 1,
            "best_score": 0.2,
            "best_prompt": "Optimized prompt...",
            "initial_prompt": "Initial prompt...",
            "progress_detail": "Done",
            "overall_progress_percent": 100.0,
            "error_message": "",
            "created_at": "2024-01-01T10:00:00",
            "updated_at": "2024-01-01T12:00:00",
            "no_improve_streak": 2,
            "carryover_seeds": [{"seed_rank": 1, "prompt": "p"}],
            "early_stop_reason": "test reason",
        }

        session = TuningSession.from_dict(data)

        assert session.session_id == "xyz789"
        assert session.status == "completed"
        assert session.best_round == 1
        assert session.best_score == 0.2
        assert session.no_improve_streak == 2
        assert session.carryover_seeds[0]["seed_rank"] == 1
        assert session.early_stop_reason == "test reason"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
