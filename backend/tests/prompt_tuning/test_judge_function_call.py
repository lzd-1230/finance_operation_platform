"""
Integration tests for JudgeLLMClient Function Call support.

Tests the call_with_tools method and tool execution loop.
"""

import pytest
import os
import sys
import json
from unittest.mock import Mock, MagicMock, patch
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from backend.prompt_tuning.judge import JudgeLLMClient, _parse_judge_response
from backend.prompt_tuning.models import (
    JudgeLLMConfig,
    TuningRound,
    TuningSession,
    BacktestCaseResult,
    ScoringWeights,
)
from backend.prompt_tuning.judge_tools import TOOL_DEFINITIONS


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def judge_config():
    """Create a Judge LLM config for testing."""
    return JudgeLLMConfig(
        api_base_url="https://api.test.com/v1",
        api_key="test-key",
        model="test-model",
        temperature=0.1,
        max_tokens=4096,
    )


@pytest.fixture
def sample_weights():
    """Create sample scoring weights."""
    return ScoringWeights(
        w_excess_return=0.4,
        w_absolute_return=0.3,
        w_max_drawdown=0.3,
    )


@pytest.fixture
def sample_round():
    """Create a sample tuning round for testing."""
    case1 = BacktestCaseResult(
        test_case={
            "stock_code": "000001",
            "start_date": "2024-01-01",
            "end_date": "2024-01-31",
            "label": "测试阶段",
        },
        status="completed",
        total_return=15.5,
        buy_and_hold_return=10.2,
        excess_return=5.3,
        max_drawdown=-8.5,
        composite_score=0.45,
    )

    return TuningRound(
        round_number=0,
        system_prompt="Test system prompt",
        backtest_results=[case1],
        avg_composite_score=0.45,
        avg_excess_return=5.3,
        avg_absolute_return=15.5,
        avg_max_drawdown=-8.5,
        status="completed",
    )


# ============================================================================
# Test: Tool Registration
# ============================================================================


def test_register_tool_executor(judge_config):
    """Test registering custom tool executors."""
    client = JudgeLLMClient(judge_config)

    # Register a custom tool executor
    def custom_executor(**kwargs):
        return {"success": True, "data": {"custom": "result"}}

    client.register_tool_executor("custom_tool", custom_executor)

    assert "custom_tool" in client._tool_executors
    assert client._tool_executors["custom_tool"] == custom_executor


# ============================================================================
# Test: call_with_tools - No Tool Calls
# ============================================================================


def test_call_with_tools_no_tool_calls(judge_config, sample_round, sample_weights):
    """Test call_with_tools when LLM doesn't call any tools."""
    client = JudgeLLMClient(judge_config)

    # Mock the OpenAI client
    mock_response = Mock()
    mock_response.choices = [
        Mock(
            finish_reason="stop",
            message=Mock(
                content=json.dumps({
                    "analysis": "Test analysis",
                    "new_prompt": "Test new prompt",
                }),
                tool_calls=None,
            ),
        )
    ]

    with patch.object(client, "_get_client") as mock_get_client:
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = client.call_with_tools(
            current_prompt="current prompt",
            current_round=sample_round,
            history_rounds=[],
            weights=sample_weights,
        )

    assert result["new_prompt"] == "Test new prompt"
    assert result["analysis"] == "Test analysis"

    # Verify the API was called with tools
    call_args = mock_client.chat.completions.create.call_args
    assert "tools" in call_args.kwargs
    assert call_args.kwargs["tool_choice"] == "auto"
    assert "max_tokens" not in call_args.kwargs


def test_call_judge_omits_max_tokens(judge_config, sample_round, sample_weights):
    """Test call_judge omits max_tokens and lets backend decide output budget."""
    client = JudgeLLMClient(judge_config)

    mock_response = Mock()
    mock_response.id = "test-response-id"
    mock_response.model = "test-model"
    mock_response.choices = [
        Mock(
            finish_reason="stop",
            message=Mock(
                content=json.dumps(
                    {
                        "analysis": "Judge analysis",
                        "new_prompt": "Updated prompt",
                    }
                ),
                tool_calls=None,
            ),
        )
    ]

    with patch.object(client, "_get_client") as mock_get_client:
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = client.call_judge(
            current_prompt="current prompt",
            current_round=sample_round,
            history_rounds=[],
            weights=sample_weights,
        )

    assert result["new_prompt"] == "Updated prompt"
    call_args = mock_client.chat.completions.create.call_args
    assert "max_tokens" not in call_args.kwargs


# ============================================================================
# Test: call_with_tools - Single Tool Call
# ============================================================================


def test_call_with_tools_single_tool_call(judge_config, sample_round, sample_weights):
    """Test call_with_tools when LLM calls a single tool."""
    client = JudgeLLMClient(judge_config)

    # First response: tool call
    mock_tool_call_response = Mock()
    mock_tool_call_response.choices = [
        Mock(
            finish_reason="tool_calls",
            message=Mock(
                content=None,
                tool_calls=[
                    Mock(
                        id="call_123",
                        function=Mock(
                            name="get_full_metrics",
                            arguments=json.dumps({"session_id": "test-session"}),
                        ),
                    )
                ],
            ),
        )
    ]

    # Second response: final answer
    mock_final_response = Mock()
    mock_final_response.choices = [
        Mock(
            finish_reason="stop",
            message=Mock(
                content=json.dumps({
                    "analysis": "Analysis after tool call",
                    "new_prompt": "Improved prompt",
                }),
                tool_calls=None,
            ),
        )
    ]

    # Mock tool executor
    def mock_get_full_metrics(**kwargs):
        return {
            "success": True,
            "data": {
                "session_id": "test-session",
                "round_summary": {"avg_composite_score": 0.45},
            },
        }

    client.register_tool_executor("get_full_metrics", mock_get_full_metrics)

    with patch.object(client, "_get_client") as mock_get_client:
        mock_client = Mock()
        # Return tool call first, then final response
        mock_client.chat.completions.create.side_effect = [
            mock_tool_call_response,
            mock_final_response,
        ]
        mock_get_client.return_value = mock_client

        result = client.call_with_tools(
            current_prompt="current prompt",
            current_round=sample_round,
            history_rounds=[],
            weights=sample_weights,
            session_id="test-session",
        )

    assert result["new_prompt"] == "Improved prompt"
    assert result["analysis"] == "Analysis after tool call"

    # Verify two API calls were made
    assert mock_client.chat.completions.create.call_count == 2


# ============================================================================
# Test: call_with_tools - Tool Execution Error
# ============================================================================


def test_call_with_tools_tool_execution_error(judge_config, sample_round, sample_weights):
    """Test call_with_tools when tool execution fails."""
    client = JudgeLLMClient(judge_config)

    # First response: tool call
    mock_tool_call_response = Mock()
    mock_tool_call_response.choices = [
        Mock(
            finish_reason="tool_calls",
            message=Mock(
                content=None,
                tool_calls=[
                    Mock(
                        id="call_456",
                        function=Mock(
                            name="get_underperform_dates",
                            arguments=json.dumps({"session_id": "invalid"}),
                        ),
                    )
                ],
            ),
        )
    ]

    # Second response: final answer with error info
    mock_final_response = Mock()
    mock_final_response.choices = [
        Mock(
            finish_reason="stop",
            message=Mock(
                content=json.dumps({
                    "analysis": "Analysis with tool error",
                    "new_prompt": "Fallback prompt",
                }),
                tool_calls=None,
            ),
        )
    ]

    # Mock tool executor that fails
    def mock_failing_tool(**kwargs):
        return {"success": False, "error": "Session not found"}

    client.register_tool_executor("get_underperform_dates", mock_failing_tool)

    with patch.object(client, "_get_client") as mock_get_client:
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = [
            mock_tool_call_response,
            mock_final_response,
        ]
        mock_get_client.return_value = mock_client

        result = client.call_with_tools(
            current_prompt="current prompt",
            current_round=sample_round,
            history_rounds=[],
            weights=sample_weights,
            session_id="invalid",
        )

    assert result["new_prompt"] == "Fallback prompt"
    assert "Analysis" in result["analysis"]


# ============================================================================
# Test: call_with_tools - Max Iterations
# ============================================================================


def test_call_with_tools_max_iterations(judge_config, sample_round, sample_weights):
    """Test call_with_tools stops after max iterations."""
    client = JudgeLLMClient(judge_config)

    # Response that always requests tool calls
    mock_tool_call_response = Mock()
    mock_tool_call_response.choices = [
        Mock(
            finish_reason="tool_calls",
            message=Mock(
                content=None,
                tool_calls=[
                    Mock(
                        id="call_loop",
                        function=Mock(
                            name="get_full_metrics",
                            arguments=json.dumps({"session_id": "test"}),
                        ),
                    )
                ],
            ),
        )
    ]

    # Mock tool executor
    def mock_tool(**kwargs):
        return {"success": True, "data": {"result": "ok"}}

    client.register_tool_executor("get_full_metrics", mock_tool)

    with patch.object(client, "_get_client") as mock_get_client:
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_tool_call_response
        mock_get_client.return_value = mock_client

        result = client.call_with_tools(
            current_prompt="current prompt",
            current_round=sample_round,
            history_rounds=[],
            weights=sample_weights,
            max_tool_iterations=3,
        )

    # Should return empty prompt after max iterations
    assert result["new_prompt"] == ""
    assert "最大工具调用次数" in result["analysis"]

    # Verify max iterations was respected
    assert mock_client.chat.completions.create.call_count == 3


# ============================================================================
# Test: call_with_tools - Tool Choice None
# ============================================================================


def test_call_with_tools_tool_choice_none(judge_config, sample_round, sample_weights):
    """Test call_with_tools with tool_choice='none' disables tool calling."""
    client = JudgeLLMClient(judge_config)

    mock_response = Mock()
    mock_response.choices = [
        Mock(
            finish_reason="stop",
            message=Mock(
                content=json.dumps({
                    "analysis": "Direct response",
                    "new_prompt": "Direct prompt",
                }),
                tool_calls=None,
            ),
        )
    ]

    with patch.object(client, "_get_client") as mock_get_client:
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = client.call_with_tools(
            current_prompt="current prompt",
            current_round=sample_round,
            history_rounds=[],
            weights=sample_weights,
            tool_choice="none",
        )

    assert result["new_prompt"] == "Direct prompt"

    # Verify tool_choice was set to "none"
    call_args = mock_client.chat.completions.create.call_args
    assert call_args.kwargs["tool_choice"] == "none"


# ============================================================================
# Test: call_with_tools - Multiple Tool Calls
# ============================================================================


def test_call_with_tools_multiple_tool_calls(judge_config, sample_round, sample_weights):
    """Test call_with_tools when LLM calls multiple tools in one turn."""
    client = JudgeLLMClient(judge_config)

    # First response: multiple tool calls
    mock_tool_call_response = Mock()
    mock_tool_call_response.choices = [
        Mock(
            finish_reason="tool_calls",
            message=Mock(
                content=None,
                tool_calls=[
                    Mock(
                        id="call_1",
                        function=Mock(
                            name="get_full_metrics",
                            arguments=json.dumps({"session_id": "test"}),
                        ),
                    ),
                    Mock(
                        id="call_2",
                        function=Mock(
                            name="compare_with_best",
                            arguments=json.dumps({"session_id": "test"}),
                        ),
                    ),
                ],
            ),
        )
    ]

    # Second response: final answer
    mock_final_response = Mock()
    mock_final_response.choices = [
        Mock(
            finish_reason="stop",
            message=Mock(
                content=json.dumps({
                    "analysis": "Analysis with multiple tools",
                    "new_prompt": "Improved prompt from multiple tools",
                }),
                tool_calls=None,
            ),
        )
    ]

    # Mock tool executors
    client.register_tool_executor("get_full_metrics", lambda **kw: {"success": True, "data": {}})
    client.register_tool_executor("compare_with_best", lambda **kw: {"success": True, "data": {}})

    with patch.object(client, "_get_client") as mock_get_client:
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = [
            mock_tool_call_response,
            mock_final_response,
        ]
        mock_get_client.return_value = mock_client

        result = client.call_with_tools(
            current_prompt="current prompt",
            current_round=sample_round,
            history_rounds=[],
            weights=sample_weights,
            session_id="test",
        )

    assert result["new_prompt"] == "Improved prompt from multiple tools"


# ============================================================================
# Test: call_with_tools - Custom Tools
# ============================================================================


def test_call_with_tools_custom_tools(judge_config, sample_round, sample_weights):
    """Test call_with_tools with custom tool definitions."""
    client = JudgeLLMClient(judge_config)

    custom_tools = [
        {
            "type": "function",
            "function": {
                "name": "custom_analysis",
                "description": "Custom analysis tool",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "param": {"type": "string"},
                    },
                },
            },
        }
    ]

    mock_response = Mock()
    mock_response.choices = [
        Mock(
            finish_reason="stop",
            message=Mock(
                content=json.dumps({
                    "analysis": "Custom analysis result",
                    "new_prompt": "Custom prompt",
                }),
                tool_calls=None,
            ),
        )
    ]

    with patch.object(client, "_get_client") as mock_get_client:
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = client.call_with_tools(
            current_prompt="current prompt",
            current_round=sample_round,
            history_rounds=[],
            weights=sample_weights,
            tools=custom_tools,
        )

    assert result["new_prompt"] == "Custom prompt"

    # Verify custom tools were used
    call_args = mock_client.chat.completions.create.call_args
    assert call_args.kwargs["tools"] == custom_tools


# ============================================================================
# Test: Tool Definitions Validity
# ============================================================================


def test_tool_definitions_valid():
    """Verify tool definitions are valid OpenAI function format."""
    assert isinstance(TOOL_DEFINITIONS, list)
    assert len(TOOL_DEFINITIONS) == 5

    tool_names = [t["function"]["name"] for t in TOOL_DEFINITIONS]
    assert "get_underperform_dates" in tool_names
    assert "get_full_metrics" in tool_names
    assert "get_key_failure_steps" in tool_names
    assert "get_step_details" in tool_names
    assert "compare_with_best" in tool_names

    # Verify each tool has required fields
    for tool in TOOL_DEFINITIONS:
        assert tool["type"] == "function"
        assert "name" in tool["function"]
        assert "description" in tool["function"]
        assert "parameters" in tool["function"]
        assert "properties" in tool["function"]["parameters"]


# ============================================================================
# Test: Pre-injected Context
# ============================================================================


def test_call_with_tools_preinjected_context(judge_config, sample_round, sample_weights):
    """Test that pre-injected context is included in the initial prompt."""
    client = JudgeLLMClient(judge_config)

    mock_response = Mock()
    mock_response.choices = [
        Mock(
            finish_reason="stop",
            message=Mock(
                content=json.dumps({
                    "analysis": "Analysis with context",
                    "new_prompt": "Prompt with context",
                }),
                tool_calls=None,
            ),
        )
    ]

    captured_messages = []

    with patch.object(client, "_get_client") as mock_get_client:
        mock_client = Mock()

        def capture_create(**kwargs):
            captured_messages.extend(kwargs.get("messages", []))
            return mock_response

        mock_client.chat.completions.create = capture_create
        mock_get_client.return_value = mock_client

        result = client.call_with_tools(
            current_prompt="current prompt",
            current_round=sample_round,
            history_rounds=[],
            weights=sample_weights,
            session_id="test-session",
            extra_context="## 分案全文分析（按用例）\n### 用例[0] 000001 测试阶段\nanalysis text",
        )

    assert result["new_prompt"] == "Prompt with context"
    assert len(captured_messages) >= 2
    assert captured_messages[0]["role"] == "system"
    assert captured_messages[1]["role"] == "user"
    assert "系统性重写" in captured_messages[1]["content"]
    assert "## 分案全文分析（按用例）" in captured_messages[1]["content"]
    assert "judge_debug" in result
    assert result["judge_debug"]["final_context_contains_full_analysis"] is True
    assert result["judge_debug"]["final_context_case_count"] >= 1


# ============================================================================
# Test: Invalid JSON Arguments
# ============================================================================


def test_call_with_tools_invalid_json_arguments(judge_config, sample_round, sample_weights):
    """Test call_with_tools handles invalid JSON in tool arguments."""
    client = JudgeLLMClient(judge_config)

    # Response with invalid JSON in arguments
    mock_tool_call_response = Mock()
    mock_tool_call_response.choices = [
        Mock(
            finish_reason="tool_calls",
            message=Mock(
                content=None,
                tool_calls=[
                    Mock(
                        id="call_invalid",
                        function=Mock(
                            name="get_full_metrics",
                            arguments="invalid json{{{",
                        ),
                    )
                ],
            ),
        )
    ]

    # Second response: final answer
    mock_final_response = Mock()
    mock_final_response.choices = [
        Mock(
            finish_reason="stop",
            message=Mock(
                content=json.dumps({
                    "analysis": "Recovered from error",
                    "new_prompt": "Fallback prompt",
                }),
                tool_calls=None,
            ),
        )
    ]

    client.register_tool_executor("get_full_metrics", lambda **kw: {"success": True, "data": {}})

    with patch.object(client, "_get_client") as mock_get_client:
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = [
            mock_tool_call_response,
            mock_final_response,
        ]
        mock_get_client.return_value = mock_client

        result = client.call_with_tools(
            current_prompt="current prompt",
            current_round=sample_round,
            history_rounds=[],
            weights=sample_weights,
        )

    assert result["new_prompt"] == "Fallback prompt"


# ============================================================================
# Test: call_with_tools - Failure Debug Payload
# ============================================================================


def test_call_with_tools_parse_failure_records_judge_debug(
    judge_config, sample_round, sample_weights
):
    """Test parse failure stores full debug payload with raw response text."""
    client = JudgeLLMClient(judge_config)

    bad_content = "This is not valid JSON output"
    mock_response = Mock()
    mock_response.choices = [
        Mock(
            finish_reason="stop",
            message=Mock(
                content=bad_content,
                tool_calls=None,
            ),
        )
    ]

    with patch.object(client, "_get_client") as mock_get_client:
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = client.call_with_tools(
            current_prompt="current prompt",
            current_round=sample_round,
            history_rounds=[],
            weights=sample_weights,
            max_tool_iterations=1,
        )

    assert result["new_prompt"] == ""
    assert result["analysis"] == "JSON解析失败"
    assert "judge_debug" in result
    assert result["judge_debug"]["failure_type"] == "json_parse_failed"
    assert result["judge_debug"]["response_text"] == bad_content
    assert result["judge_debug"]["response_len"] == len(bad_content)
    assert result["judge_debug"]["iteration"] == 1


def test_call_with_tools_invalid_tool_arguments_recorded_in_debug(
    judge_config, sample_round, sample_weights
):
    """Test invalid tool-call JSON arguments are persisted in debug payload."""
    client = JudgeLLMClient(judge_config)

    mock_tool_call_response = Mock()
    mock_tool_call_response.choices = [
        Mock(
            finish_reason="tool_calls",
            message=Mock(
                content=None,
                tool_calls=[
                    Mock(
                        id="call_invalid",
                        function=Mock(
                            name="get_full_metrics",
                            arguments="invalid json{{{",
                        ),
                    )
                ],
            ),
        )
    ]

    with patch.object(client, "_get_client") as mock_get_client:
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_tool_call_response
        mock_get_client.return_value = mock_client

        result = client.call_with_tools(
            current_prompt="current prompt",
            current_round=sample_round,
            history_rounds=[],
            weights=sample_weights,
            max_tool_iterations=1,
        )

    assert result["new_prompt"] == ""
    assert "达到最大工具调用次数" in result["analysis"]
    assert "judge_debug" in result
    assert result["judge_debug"]["failure_type"] == "max_tool_iterations_reached"
    assert result["judge_debug"]["tool_calls_executed_count"] == 1
    assert result["judge_debug"]["last_tool_argument_error"]["failure_type"] == (
        "tool_arguments_json_decode_failed"
    )
    assert result["judge_debug"]["last_tool_argument_error"]["raw_arguments"] == (
        "invalid json{{{"
    )


def test_call_case_analysis_with_tools_injects_stock_code_and_parses_summary(
    judge_config, sample_round, sample_weights
):
    """Case-analysis mode should bind stock_code/session/round and return case_summary."""
    client = JudgeLLMClient(judge_config)
    case_payload = sample_round.backtest_results[0].to_dict(include_details=False)
    stock_code = case_payload["test_case"]["stock_code"]
    captured_args = {}

    mock_tool_call_response = Mock()
    mock_tool_call_response.choices = [
        Mock(
            finish_reason="tool_calls",
            message=Mock(
                content=None,
                tool_calls=[
                    Mock(
                        id="call_case_1",
                        function=type(
                            "FunctionCall",
                            (),
                            {
                                "name": "get_full_metrics",
                                "arguments": json.dumps({"session_id": "wrong-session", "stock_code": "wrong"}),
                            },
                        )(),
                    )
                ],
            ),
        )
    ]
    mock_final_response = Mock()
    mock_final_response.choices = [
        Mock(
            finish_reason="stop",
            message=Mock(
                content=json.dumps(
                    {
                        "analysis": "单用例分析完成",
                        "case_summary": {
                            "stock_code": stock_code,
                            "case_label": "测试阶段",
                            "main_defects": ["追涨过早"],
                            "evidence": [{"date": "2024-01-10", "step": 5, "issue": "高位追涨"}],
                            "root_causes": ["状态识别过于激进"],
                            "fix_directions": ["增加趋势衰减过滤"],
                            "severity": "high",
                            "confidence": 0.88,
                        },
                    }
                ),
                tool_calls=None,
            ),
        )
    ]

    def _mock_get_full_metrics(**kwargs):
        captured_args.update(kwargs)
        return {"success": True, "data": {"ok": 1}}

    client.register_tool_executor("get_full_metrics", _mock_get_full_metrics)

    with patch.object(client, "_get_client") as mock_get_client:
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = [
            mock_tool_call_response,
            mock_final_response,
        ]
        mock_get_client.return_value = mock_client

        result = client.call_case_analysis_with_tools(
            current_prompt="current prompt",
            current_round=sample_round,
            case_result=case_payload,
            weights=sample_weights,
            session_id="session-case-1",
            round_number=0,
            case_index=0,
        )

    assert result["analysis"] == "单用例分析完成"
    assert result["case_summary"]["stock_code"] == stock_code
    assert result["case_summary"]["main_defects"] == ["追涨过早"]
    assert captured_args["session_id"] == "session-case-1"
    assert captured_args["round_num"] == 0
    assert captured_args["stock_code"] == stock_code
    for idx, call in enumerate(mock_client.chat.completions.create.call_args_list):
        assert "max_tokens" not in call.kwargs
        if idx == 0:
            assert call.kwargs["tool_choice"] == "auto"


def test_call_case_analysis_with_tools_degrades_after_repeated_tool_errors(
    judge_config, sample_round, sample_weights
):
    """Case mode should stop repeated failed tool loops and force final JSON output."""
    client = JudgeLLMClient(judge_config)
    case_payload = sample_round.backtest_results[0].to_dict(include_details=False)

    repeated_bad_tool_call = Mock()
    repeated_bad_tool_call.choices = [
        Mock(
            finish_reason="tool_calls",
            message=Mock(
                content=None,
                tool_calls=[
                    Mock(
                        id="call_case_bad",
                        function=type(
                            "FunctionCall",
                            (),
                            {
                                "name": "get_full_metrics",
                                "arguments": "invalid-json",
                            },
                        )(),
                    )
                ],
            ),
        )
    ]
    mock_final_response = Mock()
    mock_final_response.choices = [
        Mock(
            finish_reason="stop",
            message=Mock(
                content=json.dumps(
                    {
                        "analysis": "基于已有结果完成总结",
                        "case_summary": {
                            "stock_code": "000001",
                            "case_label": "测试阶段",
                            "main_defects": ["信息不足时收敛输出"],
                            "root_causes": ["工具参数持续错误"],
                            "fix_directions": ["增加工具参数校验与降级"],
                            "severity": "medium",
                            "confidence": 0.66,
                        },
                    }
                ),
                tool_calls=None,
            ),
        )
    ]

    with patch.object(client, "_get_client") as mock_get_client:
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = [
            repeated_bad_tool_call,
            repeated_bad_tool_call,
            mock_final_response,
        ]
        mock_get_client.return_value = mock_client

        result = client.call_case_analysis_with_tools(
            current_prompt="current prompt",
            current_round=sample_round,
            case_result=case_payload,
            weights=sample_weights,
            session_id="session-case-degrade",
            round_number=0,
            case_index=0,
            max_tool_iterations=5,
        )

    assert result["analysis"] == "基于已有结果完成总结"
    trace_summary = result["judge_debug"]["tool_trace_summary"]
    assert trace_summary["degrade_triggered"] is True
    assert trace_summary["degrade_reason_code"] == "tool_error_repeated"
    assert mock_client.chat.completions.create.call_count == 3
    call_args_list = mock_client.chat.completions.create.call_args_list
    assert call_args_list[0].kwargs["tool_choice"] == "auto"
    assert call_args_list[1].kwargs["tool_choice"] == "auto"
    assert call_args_list[2].kwargs["tool_choice"] == "none"


def test_call_with_tools_degrades_on_repeated_plan_without_new_result(
    judge_config, sample_round, sample_weights
):
    """Final synthesis should degrade when repeated tool plans produce no new information."""
    client = JudgeLLMClient(judge_config)

    repeated_tool_call = Mock()
    repeated_tool_call.choices = [
        Mock(
            finish_reason="tool_calls",
            message=Mock(
                content=None,
                tool_calls=[
                    Mock(
                        id="call_loop",
                        function=type(
                            "FunctionCall",
                            (),
                            {
                                "name": "get_full_metrics",
                                "arguments": json.dumps({"session_id": "test"}),
                            },
                        )(),
                    )
                ],
            ),
        )
    ]
    mock_final_response = Mock()
    mock_final_response.choices = [
        Mock(
            finish_reason="stop",
            message=Mock(
                content=json.dumps(
                    {
                        "analysis": "最终总结",
                        "new_prompt": "收敛后的Prompt",
                    }
                ),
                tool_calls=None,
            ),
        )
    ]

    client.register_tool_executor(
        "get_full_metrics",
        lambda **kwargs: {"success": True, "data": {"round_summary": {"avg_composite_score": 0.42}}},
    )

    with patch.object(client, "_get_client") as mock_get_client:
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = [
            repeated_tool_call,
            repeated_tool_call,
            mock_final_response,
        ]
        mock_get_client.return_value = mock_client

        result = client.call_with_tools(
            current_prompt="current prompt",
            current_round=sample_round,
            history_rounds=[],
            weights=sample_weights,
            session_id="test",
            max_tool_iterations=5,
        )

    assert result["new_prompt"] == "收敛后的Prompt"
    trace_summary = result["judge_debug"]["tool_trace_summary"]
    assert trace_summary["degrade_triggered"] is True
    assert trace_summary["degrade_reason_code"] == "repeated_plan_no_progress"
    assert mock_client.chat.completions.create.call_count == 3
    call_args_list = mock_client.chat.completions.create.call_args_list
    assert call_args_list[0].kwargs["tool_choice"] == "auto"
    assert call_args_list[1].kwargs["tool_choice"] == "auto"
    assert call_args_list[2].kwargs["tool_choice"] == "none"


# ============================================================================
# Run Tests
# ============================================================================


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
