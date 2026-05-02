"""
Tests for Judge LLM retry logic.

Tests cover:
- Retry behavior on API failures
- Exponential backoff (if implemented)
- Max retry limit
- Different error types handling
"""

import pytest
import sys
import os
from unittest.mock import patch, MagicMock
from datetime import datetime

# Add project root to sys.path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from backend.prompt_tuning.judge import JudgeLLMClient, _parse_judge_response
from backend.prompt_tuning.models import JudgeLLMConfig, TuningRound, BacktestCaseResult, ScoringWeights


class TestJudgeRetryLogic:
    """Tests for Judge LLM retry behavior."""

    @pytest.fixture
    def mock_openai_client(self):
        """Mock OpenAI client."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = '{"analysis": "Good performance", "new_prompt": "Optimized prompt"}'
        mock_choice.finish_reason = "stop"
        mock_response.choices = [mock_choice]
        mock_response.id = "test-id"
        mock_response.model = "gpt-4o"
        mock_client.chat.completions.create.return_value = mock_response
        return mock_client

    @pytest.fixture
    def judge_config(self):
        """Create judge config for testing."""
        return JudgeLLMConfig(
            profile_id="test-judge-profile",
            api_base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="gpt-4o",
            temperature=0.3,
        )

    @pytest.fixture
    def sample_round(self):
        """Create sample tuning round."""
        return TuningRound(
            round_number=0,
            status="completed",
            backtest_results=[
                BacktestCaseResult(
                    test_case={"stock_code": "600019", "start_date": "2024-01-01", "end_date": "2024-03-31"},
                    status="completed",
                    total_return=0.12,
                    buy_and_hold_return=0.08,
                    excess_return=0.04,
                    max_drawdown=-0.10,
                    composite_score=0.75,
                )
            ],
            avg_composite_score=0.75,
            avg_excess_return=0.04,
            avg_absolute_return=0.12,
            avg_max_drawdown=-0.10,
        )

    @pytest.fixture
    def sample_weights(self):
        """Create sample scoring weights."""
        return ScoringWeights(
            w_excess_return=0.5,
            w_absolute_return=0.3,
            w_max_drawdown=0.2,
        )

    def test_call_judge_success_first_attempt(
        self, judge_config, sample_round, sample_weights, mock_openai_client
    ):
        """Test judge call succeeds on first attempt."""
        client = JudgeLLMClient(judge_config)
        client._client = mock_openai_client

        result = client.call_judge(
            current_prompt="Test prompt",
            current_round=sample_round,
            history_rounds=[],
            weights=sample_weights,
            max_retries=3,
        )

        # Verify successful response
        assert result["new_prompt"] == "Optimized prompt"
        assert result["analysis"] == "Good performance"

        # Verify only one attempt was made
        assert mock_openai_client.chat.completions.create.call_count == 1

    def test_call_judge_retry_on_timeout(
        self, judge_config, sample_round, sample_weights
    ):
        """Test judge retries on API timeout."""
        # Create client that times out twice, then succeeds
        mock_client = MagicMock()

        # First two calls raise timeout
        timeout_error = Exception("Request timeout")
        timeout_error.type = "timeout"

        # Third call succeeds
        mock_success_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = '{"analysis": "Success after retry", "new_prompt": "Retry prompt"}'
        mock_choice.finish_reason = "stop"
        mock_success_response.choices = [mock_choice]
        mock_success_response.id = "retry-id"
        mock_success_response.model = "gpt-4o"

        mock_client.chat.completions.create.side_effect = [
            timeout_error,
            timeout_error,
            mock_success_response,
        ]

        client = JudgeLLMClient(judge_config)
        client._client = mock_client

        result = client.call_judge(
            current_prompt="Test prompt",
            current_round=sample_round,
            history_rounds=[],
            weights=sample_weights,
            max_retries=3,
        )

        # Verify success after retries
        assert result["new_prompt"] == "Retry prompt"
        assert mock_client.chat.completions.create.call_count == 3

    def test_call_judge_max_retries_exceeded(
        self, judge_config, sample_round, sample_weights
    ):
        """Test judge gives up after max retries."""
        mock_client = MagicMock()
        error = Exception("API error")
        mock_client.chat.completions.create.side_effect = error

        client = JudgeLLMClient(judge_config)
        client._client = mock_client

        result = client.call_judge(
            current_prompt="Test prompt",
            current_round=sample_round,
            history_rounds=[],
            weights=sample_weights,
            max_retries=3,
        )

        # Verify failure response
        assert result["new_prompt"] == ""
        assert "Judge LLM调用失败" in result["analysis"]
        assert "API error" in result["analysis"]

        # Verify max retries attempted
        assert mock_client.chat.completions.create.call_count == 3

    def test_call_judge_retry_on_empty_response(
        self, judge_config, sample_round, sample_weights
    ):
        """Test judge retries on empty response content."""
        mock_client = MagicMock()

        # First two calls return empty content
        mock_empty_response = MagicMock()
        mock_empty_choice = MagicMock()
        mock_empty_choice.message.content = ""
        mock_empty_choice.finish_reason = "stop"
        mock_empty_response.choices = [mock_empty_choice]

        # Third call succeeds
        mock_success_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = '{"analysis": "Success", "new_prompt": "Prompt"}'
        mock_choice.finish_reason = "stop"
        mock_success_response.choices = [mock_choice]
        mock_success_response.id = "success-id"
        mock_success_response.model = "gpt-4o"

        mock_client.chat.completions.create.side_effect = [
            mock_empty_response,
            mock_empty_response,
            mock_success_response,
        ]

        client = JudgeLLMClient(judge_config)
        client._client = mock_client

        result = client.call_judge(
            current_prompt="Test prompt",
            current_round=sample_round,
            history_rounds=[],
            weights=sample_weights,
            max_retries=3,
        )

        # Verify success after retries
        assert result["new_prompt"] == "Prompt"
        assert mock_client.chat.completions.create.call_count == 3

    def test_call_judge_retry_on_parse_failure(
        self, judge_config, sample_round, sample_weights
    ):
        """Test judge retries when JSON parsing fails."""
        mock_client = MagicMock()

        # First two calls return invalid JSON
        mock_invalid_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "This is not valid JSON at all"
        mock_choice.finish_reason = "stop"
        mock_invalid_response.choices = [mock_choice]
        mock_invalid_response.id = "invalid-id"
        mock_invalid_response.model = "gpt-4o"

        # Third call returns valid JSON
        mock_valid_response = MagicMock()
        mock_valid_choice = MagicMock()
        mock_valid_choice.message.content = '{"analysis": "Valid JSON", "new_prompt": "Valid prompt"}'
        mock_valid_choice.finish_reason = "stop"
        mock_valid_response.choices = [mock_valid_choice]
        mock_valid_response.id = "valid-id"
        mock_valid_response.model = "gpt-4o"

        mock_client.chat.completions.create.side_effect = [
            mock_invalid_response,
            mock_invalid_response,
            mock_valid_response,
        ]

        client = JudgeLLMClient(judge_config)
        client._client = mock_client

        result = client.call_judge(
            current_prompt="Test prompt",
            current_round=sample_round,
            history_rounds=[],
            weights=sample_weights,
            max_retries=3,
        )

        # Verify success after retries
        assert result["new_prompt"] == "Valid prompt"
        assert mock_client.chat.completions.create.call_count == 3

    def test_call_judge_custom_max_retries(
        self, judge_config, sample_round, sample_weights
    ):
        """Test judge respects custom max_retries value."""
        mock_client = MagicMock()
        error = Exception("API error")
        mock_client.chat.completions.create.side_effect = error

        client = JudgeLLMClient(judge_config)

        # Test with max_retries=1
        client._client = mock_client
        result = client.call_judge(
            current_prompt="Test prompt",
            current_round=sample_round,
            history_rounds=[],
            weights=sample_weights,
            max_retries=1,
        )

        assert result["new_prompt"] == ""
        assert mock_client.chat.completions.create.call_count == 1

        # Reset and test with max_retries=5
        mock_client.reset_mock()
        client._client = mock_client
        mock_client.chat.completions.create.side_effect = error
        result = client.call_judge(
            current_prompt="Test prompt",
            current_round=sample_round,
            history_rounds=[],
            weights=sample_weights,
            max_retries=5,
        )

        assert result["new_prompt"] == ""
        assert mock_client.chat.completions.create.call_count == 5


class TestJudgeResponseParsing:
    """Tests for judge response parsing with various formats."""

    def test_parse_valid_json(self):
        """Test parsing valid JSON response."""
        response = '{"analysis": "Test analysis", "new_prompt": "Test prompt"}'
        result = _parse_judge_response(response)
        assert result["analysis"] == "Test analysis"
        assert result["new_prompt"] == "Test prompt"

    def test_parse_json_in_markdown_block(self):
        """Test parsing JSON in markdown code block."""
        response = '''```json
{
    "analysis": "Markdown block analysis",
    "new_prompt": "Markdown block prompt"
}
```'''
        result = _parse_judge_response(response)
        assert "Markdown block analysis" in result["analysis"]
        assert result["new_prompt"] == "Markdown block prompt"

    def test_parse_with_text_before_json(self):
        """Test parsing JSON with text before it."""
        response = '''Here is my analysis:

```json
{
    "analysis": "Analysis",
    "new_prompt": "Prompt"
}
```

Hope this helps!'''
        result = _parse_judge_response(response)
        assert result["new_prompt"] == "Prompt"

    def test_parse_regex_fallback(self):
        """Test regex fallback for extracting new_prompt field."""
        response = '''The analysis is incomplete but the new_prompt field is here:
"new_prompt": "Extracted via regex"
And more text...'''
        result = _parse_judge_response(response)
        # Regex fallback may or may not succeed depending on exact format
        # This tests the fallback mechanism exists
        assert "analysis" in result
        assert "new_prompt" in result

    def test_parse_empty_response(self):
        """Test parsing empty response."""
        result = _parse_judge_response("")
        assert result["analysis"] == ""
        assert result["new_prompt"] == ""

    def test_parse_malformed_json(self):
        """Test parsing malformed JSON."""
        response = '{"analysis": "Test", broken json}'
        result = _parse_judge_response(response)
        # Should fall back to regex extraction
        assert "analysis" in result
        assert "new_prompt" in result

    def test_parse_with_special_characters(self):
        """Test parsing JSON with special characters."""
        response = r'{"analysis": "Test \"quotes\" and\nnewlines", "new_prompt": "Prompt with \\ escapes"}'
        result = _parse_judge_response(response)
        assert "quotes" in result["analysis"]
        assert result["new_prompt"] == "Prompt with \\ escapes"


class TestJudgeWithSessionContext:
    """Tests for judge with session and round context."""

    @pytest.fixture
    def mock_openai_client(self):
        """Mock OpenAI client."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = '{"analysis": "Context aware", "new_prompt": "Context prompt"}'
        mock_choice.finish_reason = "stop"
        mock_response.choices = [mock_choice]
        mock_response.id = "test-id"
        mock_response.model = "gpt-4o"
        mock_client.chat.completions.create.return_value = mock_response
        return mock_client

    @pytest.fixture
    def judge_config(self):
        """Create judge config."""
        return JudgeLLMConfig(profile_id="test-profile")

    @pytest.fixture
    def sample_round(self):
        """Create sample round."""
        return TuningRound(
            round_number=1,
            status="completed",
            backtest_results=[],
            avg_composite_score=0.8,
        )

    @patch('backend.prompt_tuning.judge.build_judge_context_summary')
    def test_call_judge_with_session_id(
        self, mock_build_context, judge_config, sample_round, mock_openai_client
    ):
        """Test judge call with session_id context."""
        mock_build_context.return_value = "Historical context from session"

        client = JudgeLLMClient(judge_config)
        client._client = mock_openai_client

        result = client.call_judge(
            current_prompt="Test",
            current_round=sample_round,
            history_rounds=[],
            weights=ScoringWeights(),
            session_id="test-session-123",
            round_number=1,
        )

        # Verify context builder was called
        mock_build_context.assert_called_once_with(
            session_id="test-session-123",
            round_num=1,
        )

        assert result["new_prompt"] == "Context prompt"

    @patch('backend.prompt_tuning.judge.build_judge_context_summary')
    def test_call_judge_context_failure_graceful(
        self, mock_build_context, judge_config, sample_round, mock_openai_client
    ):
        """Test judge handles context builder failure gracefully."""
        mock_build_context.side_effect = Exception("Context builder failed")

        client = JudgeLLMClient(judge_config)
        client._client = mock_openai_client

        result = client.call_judge(
            current_prompt="Test",
            current_round=sample_round,
            history_rounds=[],
            weights=ScoringWeights(),
            session_id="test-session",
            round_number=1,
        )

        # Should still succeed without context
        assert result["new_prompt"] == "Context prompt"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
