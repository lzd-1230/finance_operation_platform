"""
Unit tests for Prompt Tuning judge module.
"""

import pytest
import json
import sys
import os

# Add project root to path (tests/prompt_tuning -> backend/tests -> backend -> project_root)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

# Direct imports from backend modules
from backend.prompt_tuning.models import (
    TuningRound,
    BacktestCaseResult,
    ScoringWeights,
    JudgeLLMConfig,
)

# Import judge functions and classes that don't depend on external API
# We'll skip JudgeLLMClient tests that require OpenAI client
from backend.prompt_tuning.judge import (
    _build_judge_user_prompt,
    _parse_judge_response,
    JUDGE_SYSTEM_PROMPT,
)

# Import JudgeLLMConfig resolution methods
# JudgeLLMClient requires OpenAI client, so we'll test config resolution separately


class TestBuildJudgeUserPrompt:
    """Tests for _build_judge_user_prompt function."""

    def test_basic_prompt_build(self):
        """Test basic prompt building."""
        current_prompt = "You are a trader."
        current_round = TuningRound(
            round_number=0,
            system_prompt=current_prompt,
            backtest_results=[
                BacktestCaseResult(
                    test_case={
                        "stock_code": "600019",
                        "start_date": "2024-01-01",
                        "end_date": "2024-06-30",
                        "label": "牛市"
                    },
                    status="completed",
                    total_return=15.0,
                    buy_and_hold_return=12.0,
                    excess_return=3.0,
                    max_drawdown=8.0,
                    composite_score=0.45
                )
            ],
            avg_composite_score=0.45,
            avg_excess_return=3.0,
            avg_absolute_return=15.0,
            avg_max_drawdown=8.0,
        )
        history_rounds = []
        weights = ScoringWeights(w_excess_return=0.4, w_absolute_return=0.3, w_max_drawdown=0.3)

        prompt = _build_judge_user_prompt(current_prompt, current_round, history_rounds, weights)

        assert "## 当前 System Prompt" in prompt
        assert "You are a trader." in prompt
        assert "## 第 1 轮回测结果" in prompt
        assert "| 股票 | 区间 | 标签 |" in prompt
        assert "600019" in prompt
        assert "评分权重" in prompt

    def test_with_history_rounds(self):
        """Test prompt building with history."""
        current_prompt = "You are a trader v2."

        # Current round
        current_round = TuningRound(
            round_number=1,
            system_prompt=current_prompt,
            backtest_results=[
                BacktestCaseResult(
                    test_case={"stock_code": "600019", "start_date": "2024-01-01", "end_date": "2024-06-30"},
                    status="completed",
                    total_return=18.0,
                    buy_and_hold_return=12.0,
                    excess_return=6.0,
                    max_drawdown=7.0,
                    composite_score=0.55
                )
            ],
            avg_composite_score=0.55,
            avg_excess_return=6.0,
            avg_absolute_return=18.0,
            avg_max_drawdown=7.0,
        )

        # Previous round
        history_rounds = [
            TuningRound(
                round_number=0,
                system_prompt="You are a trader v1.",
                avg_composite_score=0.40,
                avg_excess_return=2.0,
                avg_absolute_return=14.0,
                avg_max_drawdown=9.0,
            )
        ]

        weights = ScoringWeights(w_excess_return=0.4, w_absolute_return=0.3, w_max_drawdown=0.3)

        prompt = _build_judge_user_prompt(current_prompt, current_round, history_rounds, weights)

        assert "## 历史轮次评分趋势" in prompt
        assert "第 1 轮: 评分=0.4000" in prompt

    def test_failed_test_case(self):
        """Test handling of failed test cases."""
        current_prompt = "You are a trader."
        current_round = TuningRound(
            round_number=0,
            system_prompt=current_prompt,
            backtest_results=[
                BacktestCaseResult(
                    test_case={"stock_code": "600019", "start_date": "2024-01-01", "end_date": "2024-06-30"},
                    status="failed",
                    error="Connection timeout"
                )
            ],
            avg_composite_score=0.0,
            avg_excess_return=0.0,
            avg_absolute_return=0.0,
            avg_max_drawdown=0.0,
        )
        history_rounds = []
        weights = ScoringWeights()

        prompt = _build_judge_user_prompt(current_prompt, current_round, history_rounds, weights)

        # 失败用例会显示"失败"状态，但不在表格中显示 error 详情
        assert "失败" in prompt
        # 测试用例数量显示在表格中
        assert "600019" in prompt

    def test_scoring_weights_display(self):
        """Test that scoring weights are properly displayed."""
        current_prompt = "You are a trader."
        current_round = TuningRound(round_number=0, system_prompt=current_prompt)
        weights = ScoringWeights(
            w_excess_return=0.5,
            w_absolute_return=0.3,
            w_max_drawdown=0.2
        )

        prompt = _build_judge_user_prompt(current_prompt, current_round, [], weights)

        assert "超额收益权重 (w1): 0.5" in prompt
        assert "绝对收益权重 (w2): 0.3" in prompt
        assert "最大回撤权重 (w3): 0.2" in prompt

    def test_analysis_context_injection(self):
        """Test MCP analysis context is appended when provided."""
        prompt = _build_judge_user_prompt(
            current_prompt="You are a trader.",
            current_round=TuningRound(round_number=0, system_prompt="You are a trader."),
            history_rounds=[],
            weights=ScoringWeights(),
            analysis_context="## MCP分析摘要\n- 首次跑输step=10",
        )
        assert "## MCP分析摘要" in prompt
        assert "首次跑输step=10" in prompt


class TestParseJudgeResponse:
    """Tests for _parse_judge_response function."""

    def test_direct_json(self):
        """Test parsing direct JSON response."""
        response = '{"analysis": "Good performance", "new_prompt": "You are a better trader."}'
        result = _parse_judge_response(response)

        assert result["analysis"] == "Good performance"
        assert result["new_prompt"] == "You are a better trader."

    def test_json_block(self):
        """Test parsing JSON in code block."""
        response = '''
Here is the analysis:

```json
{
  "analysis": "Improved returns",
  "new_prompt": "You are an expert trader with risk management."
}
```
'''
        result = _parse_judge_response(response)

        assert result["analysis"] == "Improved returns"
        assert "expert trader" in result["new_prompt"]

    def test_with_escaped_newlines(self):
        """Test parsing with escaped newlines in JSON."""
        response = r'{"analysis": "Analysis text", "new_prompt": "Line 1\nLine 2\nLine 3"}'
        result = _parse_judge_response(response)

        assert result["analysis"] == "Analysis text"
        assert "Line 1\nLine 2\nLine 3" in result["new_prompt"]

    def test_fallback_response(self):
        """Test fallback when parsing fails."""
        response = "Here is my suggestion for the new prompt: You should be more aggressive."
        result = _parse_judge_response(response)

        # Should return empty if no valid JSON found
        assert result["new_prompt"] == ""


class TestJudgeSystemPrompt:
    """Tests for judge system prompt content."""

    def test_system_prompt_contains_key_elements(self):
        """Test that system prompt contains key elements."""
        # Prompt is in English, check for English keywords
        assert "Scoring Formula" in JUDGE_SYSTEM_PROMPT
        assert "Composite Score" in JUDGE_SYSTEM_PROMPT
        assert "Excess Return" in JUDGE_SYSTEM_PROMPT
        assert "Absolute Return" in JUDGE_SYSTEM_PROMPT
        assert "Max Drawdown" in JUDGE_SYSTEM_PROMPT

    def test_system_prompt_contains_constraints(self):
        """Test that system prompt contains constraints."""
        assert '{"action": float' in JUDGE_SYSTEM_PROMPT
        assert '"reasoning": "string"' in JUDGE_SYSTEM_PROMPT
        assert "[-1.0, 1.0]" in JUDGE_SYSTEM_PROMPT

    def test_system_prompt_output_format(self):
        """Test that output format is specified."""
        assert '"analysis":' in JUDGE_SYSTEM_PROMPT
        assert '"new_prompt":' in JUDGE_SYSTEM_PROMPT


# Note: Configuration resolution tests (TestJudgeLLMConfigResolution, TestJudgeLLMClientWithProfile)
# have been moved to test_judge_config.py to avoid import issues with pytest module discovery.


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
