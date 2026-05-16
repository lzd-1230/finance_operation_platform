"""
Tests for Judge tool call event payload in prompt tuning orchestrator.
"""

import os
import sys
import types
import asyncio
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

# Add project root to sys.path
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Optional dependency used by streaming.sse_endpoint during orchestrator import.
if "sse_starlette" not in sys.modules:
    sse_starlette_stub = types.ModuleType("sse_starlette")
    sse_starlette_stub.EventSourceResponse = object
    sys.modules["sse_starlette"] = sse_starlette_stub

from backend.prompt_tuning.models import TuningRound, TuningSession, BacktestCaseResult
from backend.prompt_tuning.orchestrator import TuningOrchestrator


def test_call_judge_tool_events_include_summary_and_round_state():
    """_call_judge should emit enriched tool payload and persist per-round tool calls."""
    async def _run():
        now = datetime.now().isoformat()
        session = TuningSession(
            session_id="tool-events-001",
            config={"test_cases": [], "max_rounds": 2},
            created_at=now,
            updated_at=now,
        )
        round_state = TuningRound(round_number=0, status="judging")
        session.rounds = [round_state]

        orchestrator = TuningOrchestrator(
            session=session,
            backtest_profile={"model": "mock"},
            judge_config={"model": "mock"},
        )

        def _fake_call_with_tools(
            current_prompt,
            current_round,
            history_rounds,
            weights,
            session_id,
            round_number,
            tools,
            tool_choice,
            max_tool_iterations,
            max_retries,
            on_tool_call,
            extra_context,
            on_tool_intent=None,
        ):
            on_tool_call(
                {
                    "tool": "get_full_metrics",
                    "arguments": {"top_n": 3, "session_id": "ignored"},
                    "result": {"items": [{"stock_code": "600519"}]},
                    "error": None,
                }
            )
            on_tool_call(
                {
                    "tool": "compare_with_best",
                    "arguments": {"focus": "drawdown"},
                    "result": {"error": "no best round yet"},
                    "error": "no best round yet",
                }
            )
            return {"analysis": "ok", "new_prompt": "optimized prompt"}

        mock_judge_client = MagicMock()
        mock_judge_client.use_function_call = True
        mock_judge_client.max_tool_iterations = 5
        mock_judge_client.call_with_tools.side_effect = _fake_call_with_tools
        orchestrator.judge_client = mock_judge_client

        mock_event_bus = MagicMock()
        mock_session_mgr = MagicMock()

        with patch(
            "backend.prompt_tuning.orchestrator.get_event_bus",
            return_value=mock_event_bus,
        ), patch(
            "backend.prompt_tuning.orchestrator.get_tuning_session_manager",
            return_value=mock_session_mgr,
        ):
            result = await orchestrator._call_judge(round_state, "base prompt")

        assert result["new_prompt"] == "optimized prompt"
        assert len(round_state.judge_tool_calls) == 2
        assert len(round_state.judge_final_tool_calls) == 2
        assert round_state.judge_tool_calls[0]["result_summary"]
        assert round_state.judge_tool_calls[0]["has_error"] is False
        assert round_state.judge_tool_calls[1]["has_error"] is True

        publish_calls = mock_event_bus.publish.call_args_list
        tool_call_events = [c for c in publish_calls if c.args[1] == "judge_tool_call"]
        complete_events = [
            c for c in publish_calls if c.args[1] == "judge_tool_calls_complete"
        ]

        assert len(tool_call_events) == 2
        assert len(complete_events) == 1

        first_payload = tool_call_events[0].args[2]
        assert "result_summary" in first_payload
        assert "has_error" in first_payload
        assert first_payload["phase"] == "final"
        assert first_payload["has_error"] is False

        complete_payload = complete_events[0].args[2]
        assert complete_payload["total_calls"] == 2
        assert complete_payload["phase"] == "final"
        assert complete_payload["summary"]["success_calls"] == 1
        assert complete_payload["summary"]["failed_calls"] == 1

    asyncio.run(_run())


def test_call_judge_case_emits_case_phase_events():
    """_call_judge_case should emit phase=case events and keep case metadata."""
    async def _run():
        now = datetime.now().isoformat()
        session = TuningSession(
            session_id="tool-events-case-001",
            config={"test_cases": [{"stock_code": "600519"}], "max_rounds": 2},
            created_at=now,
            updated_at=now,
        )
        round_state = TuningRound(round_number=0, status="judging")
        session.rounds = [round_state]

        orchestrator = TuningOrchestrator(
            session=session,
            backtest_profile={"model": "mock"},
            judge_config={"model": "mock"},
        )

        def _fake_case_call(
            current_prompt,
            current_round,
            case_result,
            weights,
            session_id,
            round_number,
            case_index,
            tools,
            tool_choice,
            max_tool_iterations,
            max_retries,
            on_tool_call,
            on_tool_intent=None,
        ):
            on_tool_call(
                {
                    "tool": "get_key_failure_steps",
                    "arguments": {"stock_code": "should-be-overridden"},
                    "result": {"failures": [{"step": 10}]},
                    "error": None,
                }
            )
            return {
                "analysis": "case analysis ok",
                "case_summary": {
                    "stock_code": "600519",
                    "case_label": "case",
                    "main_defects": ["追涨时机过早"],
                    "evidence": [{"date": "2024-01-10", "step": 10, "issue": "高位追涨"}],
                    "root_causes": ["状态识别偏激进"],
                    "fix_directions": ["增加趋势衰减过滤"],
                    "severity": "high",
                    "confidence": 0.82,
                },
            }

        mock_judge_client = MagicMock()
        mock_judge_client.call_case_analysis_with_tools.side_effect = _fake_case_call
        mock_judge_client.max_tool_iterations = 5
        orchestrator.judge_client = mock_judge_client

        case_result = BacktestCaseResult(
            test_case={
                "stock_code": "600519",
                "label": "case",
                "start_date": "2024-01-01",
                "end_date": "2024-02-01",
            },
            status="completed",
            total_return=2.5,
            buy_and_hold_return=4.5,
            excess_return=-2.0,
            max_drawdown=-6.0,
            composite_score=0.31,
        )

        mock_event_bus = MagicMock()
        mock_session_mgr = MagicMock()

        with patch(
            "backend.prompt_tuning.orchestrator.get_event_bus",
            return_value=mock_event_bus,
        ), patch(
            "backend.prompt_tuning.orchestrator.get_tuning_session_manager",
            return_value=mock_session_mgr,
        ):
            result = await orchestrator._call_judge_case(
                round_state=round_state,
                current_prompt="base prompt",
                case_result=case_result,
                case_index=0,
            )

        assert result["case_summary"]["stock_code"] == "600519"

        publish_calls = mock_event_bus.publish.call_args_list
        tool_call_events = [c for c in publish_calls if c.args[1] == "judge_tool_call"]
        complete_events = [c for c in publish_calls if c.args[1] == "judge_tool_calls_complete"]

        assert len(tool_call_events) == 1
        assert len(complete_events) == 1
        assert tool_call_events[0].args[2]["phase"] == "case"
        assert tool_call_events[0].args[2]["case_index"] == 0
        assert tool_call_events[0].args[2]["stock_code"] == "600519"
        assert complete_events[0].args[2]["phase"] == "case"

    asyncio.run(_run())


def test_orchestrator_uses_streaming_event_bus_symbol():
    """Guard against regressing to non-existent backend.prompt_tuning.event_bus import."""
    import inspect
    from backend.prompt_tuning import orchestrator as orchestrator_module

    source = inspect.getsource(orchestrator_module.TuningOrchestrator._call_judge)
    assert "backend.prompt_tuning.event_bus" not in source


def test_run_uses_n_plus_1_judge_flow_for_multi_cases():
    """For one tunable round with n cases, orchestrator should run n case analyses + 1 final synthesis."""
    async def _run():
        now = datetime.now().isoformat()
        test_cases = [
            {"stock_code": "600519", "label": "白酒"},
            {"stock_code": "601919", "label": "航运"},
        ]
        session = TuningSession(
            session_id="multi-case-flow-001",
            config={"test_cases": test_cases, "max_rounds": 2, "scoring_weights": {}},
            initial_prompt="base prompt",
            created_at=now,
            updated_at=now,
        )

        orchestrator = TuningOrchestrator(
            session=session,
            backtest_profile={"model": "mock"},
            judge_config={"model": "mock"},
        )

        mock_state_mgr = MagicMock()
        async def _fake_async_save(_session):
            return None
        mock_state_mgr.async_save_session = _fake_async_save
        mock_state_mgr.save_session = MagicMock()

        mock_session_mgr = MagicMock()
        mock_session_mgr.is_cancelled.return_value = False

        mock_event_bus = MagicMock()

        case_call_count = {"count": 0}
        final_call_count = {"count": 0}
        captured_final_context = {"text": ""}

        async def _fake_run_backtests(round_state):
            round_state.backtest_results = [
                BacktestCaseResult(
                    test_case={
                        "stock_code": "600519",
                        "label": "白酒",
                        "start_date": "2024-01-01",
                        "end_date": "2024-02-01",
                    },
                    status="completed",
                    total_return=10.0,
                    buy_and_hold_return=8.0,
                    excess_return=2.0,
                    max_drawdown=-6.0,
                    composite_score=0.42,
                ),
                BacktestCaseResult(
                    test_case={
                        "stock_code": "601919",
                        "label": "航运",
                        "start_date": "2024-01-01",
                        "end_date": "2024-02-01",
                    },
                    status="completed",
                    total_return=6.0,
                    buy_and_hold_return=7.0,
                    excess_return=-1.0,
                    max_drawdown=-5.0,
                    composite_score=0.31,
                ),
            ]

        async def _fake_call_judge_case(round_state, current_prompt, case_result, case_index):
            case_call_count["count"] += 1
            stock_code = case_result.test_case.get("stock_code")
            label = case_result.test_case.get("label")
            return {
                "analysis": f"{stock_code} case analysis",
                "case_summary": {
                    "stock_code": stock_code,
                    "case_label": label,
                    "main_defects": ["状态识别滞后"],
                    "evidence": [{"date": "2024-01-10", "step": 8, "issue": "错过加仓"}],
                    "root_causes": ["趋势加速识别阈值偏高"],
                    "fix_directions": ["降低加速状态触发门槛"],
                    "severity": "medium",
                    "confidence": 0.7,
                },
            }

        async def _fake_call_judge(round_state, current_prompt, extra_context=""):
            final_call_count["count"] += 1
            captured_final_context["text"] = extra_context
            return {
                "analysis": "final synthesis",
                "new_prompt": "optimized prompt",
            }

        mock_judge_client = MagicMock()
        mock_judge_client.use_function_call = True
        mock_judge_client.max_tool_iterations = 5

        with patch(
            "backend.prompt_tuning.orchestrator.get_tuning_state_manager",
            return_value=mock_state_mgr,
        ), patch(
            "backend.prompt_tuning.orchestrator.get_tuning_session_manager",
            return_value=mock_session_mgr,
        ), patch(
            "backend.prompt_tuning.orchestrator.get_event_bus",
            return_value=mock_event_bus,
        ), patch(
            "backend.prompt_tuning.orchestrator.JudgeLLMClient",
            return_value=mock_judge_client,
        ), patch.object(
            orchestrator,
            "_run_backtests_for_round",
            side_effect=_fake_run_backtests,
        ), patch.object(
            orchestrator,
            "_call_judge_case",
            side_effect=_fake_call_judge_case,
        ), patch.object(
            orchestrator,
            "_call_judge",
            side_effect=_fake_call_judge,
        ):
            await orchestrator.run()

        assert session.status == "completed"
        assert case_call_count["count"] == len(test_cases)
        assert final_call_count["count"] == 1
        assert len(session.rounds[0].judge_case_analyses) == len(test_cases)
        assert session.rounds[0].judge_suggested_prompt == "optimized prompt"
        assert session.rounds[0].judge_analysis == "final synthesis"
        assert "## 分案结构化摘要（本轮持久化记录）" in captured_final_context["text"]
        assert "## 分案全文分析（按用例）" in captured_final_context["text"]
        assert "600519 case analysis" in captured_final_context["text"]
        assert "601919 case analysis" in captured_final_context["text"]

    asyncio.run(_run())


def test_run_case_debug_trace_only_should_not_block_final_synthesis():
    """Case judge_debug with only trace summary should not be treated as failure."""
    async def _run():
        now = datetime.now().isoformat()
        test_cases = [
            {"stock_code": "600519", "label": "白酒"},
            {"stock_code": "601919", "label": "航运"},
        ]
        session = TuningSession(
            session_id="multi-case-trace-only-001",
            config={"test_cases": test_cases, "max_rounds": 2, "scoring_weights": {}},
            initial_prompt="base prompt",
            created_at=now,
            updated_at=now,
        )

        orchestrator = TuningOrchestrator(
            session=session,
            backtest_profile={"model": "mock"},
            judge_config={"model": "mock"},
        )

        mock_state_mgr = MagicMock()

        async def _fake_async_save(_session):
            return None

        mock_state_mgr.async_save_session = _fake_async_save
        mock_state_mgr.save_session = MagicMock()

        mock_session_mgr = MagicMock()
        mock_session_mgr.is_cancelled.return_value = False
        mock_event_bus = MagicMock()

        case_call_count = {"count": 0}
        final_call_count = {"count": 0}

        async def _fake_run_backtests(round_state):
            round_state.backtest_results = [
                BacktestCaseResult(
                    test_case={"stock_code": "600519", "label": "白酒"},
                    status="completed",
                    total_return=10.0,
                    buy_and_hold_return=8.0,
                    excess_return=2.0,
                    max_drawdown=-6.0,
                    composite_score=0.42,
                ),
                BacktestCaseResult(
                    test_case={"stock_code": "601919", "label": "航运"},
                    status="completed",
                    total_return=6.0,
                    buy_and_hold_return=7.0,
                    excess_return=-1.0,
                    max_drawdown=-5.0,
                    composite_score=0.31,
                ),
            ]

        async def _fake_call_judge_case(round_state, current_prompt, case_result, case_index):
            case_call_count["count"] += 1
            stock_code = case_result.test_case.get("stock_code")
            return {
                "analysis": f"{stock_code} case analysis",
                "case_summary": {
                    "stock_code": stock_code,
                    "case_label": case_result.test_case.get("label"),
                    "main_defects": ["状态识别滞后"],
                    "fix_directions": ["降低阈值"],
                },
                "judge_debug": {"tool_trace_summary": {"tool_calls_executed_count": 1}},
            }

        async def _fake_call_judge(round_state, current_prompt, extra_context=""):
            final_call_count["count"] += 1
            return {"analysis": "final synthesis", "new_prompt": "optimized prompt"}

        mock_judge_client = MagicMock()
        mock_judge_client.use_function_call = True
        mock_judge_client.max_tool_iterations = 5

        with patch(
            "backend.prompt_tuning.orchestrator.get_tuning_state_manager",
            return_value=mock_state_mgr,
        ), patch(
            "backend.prompt_tuning.orchestrator.get_tuning_session_manager",
            return_value=mock_session_mgr,
        ), patch(
            "backend.prompt_tuning.orchestrator.get_event_bus",
            return_value=mock_event_bus,
        ), patch(
            "backend.prompt_tuning.orchestrator.JudgeLLMClient",
            return_value=mock_judge_client,
        ), patch.object(
            orchestrator, "_run_backtests_for_round", side_effect=_fake_run_backtests
        ), patch.object(
            orchestrator, "_call_judge_case", side_effect=_fake_call_judge_case
        ), patch.object(
            orchestrator, "_call_judge", side_effect=_fake_call_judge
        ):
            await orchestrator.run()

        assert session.status == "completed"
        assert case_call_count["count"] == len(test_cases)
        assert final_call_count["count"] == 1
        assert all(c["status"] == "completed" for c in session.rounds[0].judge_case_analyses)

    asyncio.run(_run())


def test_run_blocks_final_synthesis_when_case_failure_type_present():
    """Any case with failure_type should block final judge synthesis for that round."""
    async def _run():
        now = datetime.now().isoformat()
        test_cases = [
            {"stock_code": "600519", "label": "白酒"},
            {"stock_code": "601919", "label": "航运"},
        ]
        session = TuningSession(
            session_id="multi-case-block-on-failure-001",
            config={"test_cases": test_cases, "max_rounds": 2, "scoring_weights": {}},
            initial_prompt="base prompt",
            created_at=now,
            updated_at=now,
        )

        orchestrator = TuningOrchestrator(
            session=session,
            backtest_profile={"model": "mock"},
            judge_config={"model": "mock"},
        )

        mock_state_mgr = MagicMock()

        async def _fake_async_save(_session):
            return None

        mock_state_mgr.async_save_session = _fake_async_save
        mock_state_mgr.save_session = MagicMock()

        mock_session_mgr = MagicMock()
        mock_session_mgr.is_cancelled.return_value = False
        mock_event_bus = MagicMock()
        final_call_count = {"count": 0}

        async def _fake_run_backtests(round_state):
            round_state.backtest_results = [
                BacktestCaseResult(
                    test_case={"stock_code": "600519", "label": "白酒"},
                    status="completed",
                    total_return=10.0,
                    buy_and_hold_return=8.0,
                    excess_return=2.0,
                    max_drawdown=-6.0,
                    composite_score=0.42,
                ),
                BacktestCaseResult(
                    test_case={"stock_code": "601919", "label": "航运"},
                    status="completed",
                    total_return=6.0,
                    buy_and_hold_return=7.0,
                    excess_return=-1.0,
                    max_drawdown=-5.0,
                    composite_score=0.31,
                ),
            ]

        async def _fake_call_judge_case(round_state, current_prompt, case_result, case_index):
            if case_index == 0:
                return {
                    "analysis": "",
                    "case_summary": {"stock_code": "600519", "case_label": "白酒"},
                    "judge_debug": {"failure_type": "max_tool_iterations_reached"},
                }
            return {
                "analysis": "ok",
                "case_summary": {
                    "stock_code": "601919",
                    "case_label": "航运",
                    "main_defects": ["趋势识别偏慢"],
                    "fix_directions": ["降低阈值"],
                },
            }

        async def _fake_call_judge(round_state, current_prompt, extra_context=""):
            final_call_count["count"] += 1
            return {"analysis": "final synthesis", "new_prompt": "optimized prompt"}

        mock_judge_client = MagicMock()
        mock_judge_client.use_function_call = True
        mock_judge_client.max_tool_iterations = 5

        with patch(
            "backend.prompt_tuning.orchestrator.get_tuning_state_manager",
            return_value=mock_state_mgr,
        ), patch(
            "backend.prompt_tuning.orchestrator.get_tuning_session_manager",
            return_value=mock_session_mgr,
        ), patch(
            "backend.prompt_tuning.orchestrator.get_event_bus",
            return_value=mock_event_bus,
        ), patch(
            "backend.prompt_tuning.orchestrator.JudgeLLMClient",
            return_value=mock_judge_client,
        ), patch.object(
            orchestrator, "_run_backtests_for_round", side_effect=_fake_run_backtests
        ), patch.object(
            orchestrator, "_call_judge_case", side_effect=_fake_call_judge_case
        ), patch.object(
            orchestrator, "_call_judge", side_effect=_fake_call_judge
        ):
            await orchestrator.run()

        assert session.status == "completed"
        assert final_call_count["count"] == 0
        assert session.rounds[0].judge_debug["failure_type"] == "case_analysis_blocked"
        assert session.rounds[0].judge_suggested_prompt == ""
        assert session.rounds[0].judge_case_analyses[0]["status"] == "failed"

    asyncio.run(_run())
