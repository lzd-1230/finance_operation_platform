"""
Tests for two-stage judge flow in tune_process.
"""

import os
import sys
import importlib
import types
import time
from datetime import datetime
from unittest.mock import MagicMock, patch


project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
if project_root not in sys.path:
    sys.path.insert(0, project_root)
backend_root = os.path.join(project_root, "backend")
if backend_root not in sys.path:
    sys.path.insert(0, backend_root)

# Optional dependency used by backend.streaming.sse_endpoint during import.
if "sse_starlette" not in sys.modules:
    sse_starlette_stub = types.ModuleType("sse_starlette")
    sse_starlette_stub.EventSourceResponse = object
    sys.modules["sse_starlette"] = sse_starlette_stub

from backend.prompt_tuning.models import (
    BacktestCaseResult,
    ScoringWeights,
    TuningRound,
    TuningSession,
)
import backend.prompt_tuning as backend_prompt_tuning_pkg

# tune_process imports from top-level `prompt_tuning.*`; bind it to backend package in tests.
sys.modules["prompt_tuning"] = backend_prompt_tuning_pkg

tune_process = importlib.import_module("backend.tune_process")


def _build_round_with_cases() -> TuningRound:
    round_state = TuningRound(round_number=0, status="judging")
    round_state.backtest_results = [
        BacktestCaseResult(
            test_case={
                "stock_code": "600519",
                "label": "白酒",
                "start_date": "2024-01-01",
                "end_date": "2024-02-01",
            },
            status="completed",
            total_return=5.2,
            buy_and_hold_return=3.1,
            excess_return=2.1,
            max_drawdown=-4.2,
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
            total_return=1.2,
            buy_and_hold_return=2.5,
            excess_return=-1.3,
            max_drawdown=-6.8,
            composite_score=0.31,
        ),
    ]
    return round_state


def test_run_judge_phase_blocks_when_case_failed():
    now = datetime.now().isoformat()
    session = TuningSession(
        session_id="judge-case-block-001",
        config={"max_rounds": 3},
        created_at=now,
        updated_at=now,
    )
    round_state = _build_round_with_cases()
    session.rounds = [round_state]

    judge_client = MagicMock()
    judge_client.max_tool_iterations = 5
    judge_client.call_case_analysis_with_tools.side_effect = [
        {
            "analysis": "case ok",
            "case_summary": {
                "stock_code": "600519",
                "case_label": "白酒",
                "main_defects": ["追涨过早"],
            },
        },
        {
            "analysis": "",
            "case_summary": {"stock_code": "601919", "case_label": "航运"},
            "judge_debug": {"failure_type": "max_tool_iterations_reached"},
        },
    ]
    judge_client.call_with_tools.return_value = {
        "analysis": "should not run",
        "new_prompt": "should-not-run",
    }

    with patch("backend.tune_process.update_tuning_state"), patch(
        "backend.tune_process.stop_requested", return_value=False
    ), patch(
        "streaming.event_bus.get_event_bus", return_value=MagicMock()
    ):
        new_prompt = tune_process._run_judge_phase_sync(
            session=session,
            round_state=round_state,
            current_prompt="base prompt",
            judge_client=judge_client,
            weights=ScoringWeights(),
            max_rounds=3,
        )

    assert new_prompt == "base prompt"
    assert judge_client.call_case_analysis_with_tools.call_count == 2
    judge_client.call_with_tools.assert_not_called()
    assert len(round_state.judge_case_analyses) == 2
    assert round_state.judge_case_analyses[1]["status"] == "failed"
    assert round_state.judge_suggested_prompt == ""
    assert round_state.judge_debug["failure_type"] == "case_analysis_blocked"


def test_run_judge_phase_runs_final_after_all_cases_success():
    now = datetime.now().isoformat()
    session = TuningSession(
        session_id="judge-case-success-001",
        config={"max_rounds": 3},
        created_at=now,
        updated_at=now,
    )
    round_state = _build_round_with_cases()
    session.rounds = [round_state]

    judge_client = MagicMock()
    judge_client.max_tool_iterations = 5
    judge_client.call_case_analysis_with_tools.side_effect = [
        {
            "analysis": "case1 ok",
            "case_summary": {
                "stock_code": "600519",
                "case_label": "白酒",
                "main_defects": ["追涨时机偏晚"],
                "root_causes": ["状态切换延迟"],
                "fix_directions": ["放宽切换阈值"],
                "evidence": [{"date": "2024-01-12", "step": 8, "issue": "错过加仓"}],
                "severity": "high",
                "confidence": 0.8,
            },
        },
        {
            "analysis": "case2 ok",
            "case_summary": {
                "stock_code": "601919",
                "case_label": "航运",
                "main_defects": ["趋势加速识别偏慢"],
                "root_causes": ["TSF阈值过高"],
                "fix_directions": ["下调TSF阈值"],
                "evidence": [{"date": "2024-01-18", "step": 13, "issue": "加仓滞后"}],
                "severity": "medium",
                "confidence": 0.7,
            },
        },
    ]
    judge_client.call_with_tools.return_value = {
        "analysis": "final synthesis",
        "new_prompt": "optimized prompt",
        "judge_debug": {"tool_trace_summary": {"total_calls": 2}},
    }

    with patch("backend.tune_process.update_tuning_state"), patch(
        "backend.tune_process.stop_requested", return_value=False
    ), patch(
        "streaming.event_bus.get_event_bus", return_value=MagicMock()
    ):
        new_prompt = tune_process._run_judge_phase_sync(
            session=session,
            round_state=round_state,
            current_prompt="base prompt",
            judge_client=judge_client,
            weights=ScoringWeights(),
            max_rounds=3,
        )

    assert new_prompt == "optimized prompt"
    assert judge_client.call_case_analysis_with_tools.call_count == 2
    assert judge_client.call_with_tools.call_count == 1
    assert len(round_state.judge_case_analyses) == 2
    assert round_state.judge_suggested_prompt == "optimized prompt"
    assert round_state.judge_analysis == "final synthesis"

    call0 = judge_client.call_case_analysis_with_tools.call_args_list[0].kwargs
    call1 = judge_client.call_case_analysis_with_tools.call_args_list[1].kwargs
    assert call0["session_id"] == "judge-case-success-001"
    assert call0["round_number"] == 0
    assert call0["case_index"] == 0
    assert call0["case_result"]["test_case"]["stock_code"] == "600519"
    assert call0["tool_choice"] == "auto"
    assert call1["case_index"] == 1
    assert call1["case_result"]["test_case"]["stock_code"] == "601919"
    assert call1["tool_choice"] == "auto"

    final_call_kwargs = judge_client.call_with_tools.call_args.kwargs
    assert "## 分案结构化摘要" in final_call_kwargs["extra_context"]
    assert "## 分案全文分析（按用例）" in final_call_kwargs["extra_context"]
    assert "600519" in final_call_kwargs["extra_context"]
    assert "601919" in final_call_kwargs["extra_context"]
    assert "case1 ok" in final_call_kwargs["extra_context"]
    assert "case2 ok" in final_call_kwargs["extra_context"]
    assert "证据:" in final_call_kwargs["extra_context"]
    assert "系统性改写" in final_call_kwargs["extra_context"]


def test_run_judge_phase_does_not_fail_when_debug_has_only_trace_summary():
    now = datetime.now().isoformat()
    session = TuningSession(
        session_id="judge-case-trace-only-001",
        config={"max_rounds": 3},
        created_at=now,
        updated_at=now,
    )
    round_state = _build_round_with_cases()
    session.rounds = [round_state]

    judge_client = MagicMock()
    judge_client.max_tool_iterations = 5
    judge_client.call_case_analysis_with_tools.side_effect = [
        {
            "analysis": "case1 ok",
            "case_summary": {
                "stock_code": "600519",
                "case_label": "白酒",
                "main_defects": ["追涨时机偏晚"],
                "fix_directions": ["放宽切换阈值"],
            },
            "judge_debug": {"tool_trace_summary": {"tool_calls_executed_count": 2}},
        },
        {
            "analysis": "case2 ok",
            "case_summary": {
                "stock_code": "601919",
                "case_label": "航运",
                "main_defects": ["趋势加速识别偏慢"],
                "fix_directions": ["下调TSF阈值"],
            },
            "judge_debug": {"tool_trace_summary": {"tool_calls_executed_count": 1}},
        },
    ]
    judge_client.call_with_tools.return_value = {
        "analysis": "final synthesis",
        "new_prompt": "optimized prompt",
    }

    with patch("backend.tune_process.update_tuning_state"), patch(
        "backend.tune_process.stop_requested", return_value=False
    ), patch(
        "streaming.event_bus.get_event_bus", return_value=MagicMock()
    ):
        new_prompt = tune_process._run_judge_phase_sync(
            session=session,
            round_state=round_state,
            current_prompt="base prompt",
            judge_client=judge_client,
            weights=ScoringWeights(),
            max_rounds=3,
        )

    assert new_prompt == "optimized prompt"
    assert round_state.judge_case_analyses[0]["status"] == "completed"
    assert round_state.judge_case_analyses[1]["status"] == "completed"
    assert round_state.judge_case_analyses[0]["failure_type"] is None
    assert round_state.judge_case_analyses[1]["failure_type"] is None
    judge_client.call_with_tools.assert_called_once()


def test_build_case_summary_context_contains_full_analysis_section():
    round_state = _build_round_with_cases()
    round_state.judge_case_analyses = [
        {
            "case_index": 0,
            "stock_code": "600519",
            "case_label": "白酒",
            "status": "completed",
            "analysis": "详细分析A",
            "case_summary": {
                "main_defects": ["缺陷A1"],
                "root_causes": ["根因A1"],
                "fix_directions": ["修复A1"],
                "evidence": [{"date": "2024-01-01", "step": 3, "issue": "信号滞后"}],
                "severity": "high",
                "confidence": 0.91,
            },
        },
        {
            "case_index": 1,
            "stock_code": "601919",
            "case_label": "航运",
            "status": "completed",
            "analysis": "详细分析B",
            "case_summary": {
                "main_defects": ["缺陷B1"],
                "root_causes": ["根因B1"],
                "fix_directions": ["修复B1"],
                "severity": "medium",
                "confidence": 0.82,
            },
        },
    ]

    context = tune_process._build_case_summary_context(round_state)
    assert "## 分案结构化摘要（本轮持久化记录）" in context
    assert "## 分案全文分析（按用例）" in context
    assert "详细分析A" in context
    assert "详细分析B" in context
    assert "证据:" in context


def test_case_pipeline_parallel_runs_judge_on_completed_case_immediately():
    now = datetime.now().isoformat()
    session = TuningSession(
        session_id="judge-case-pipeline-001",
        config={"max_rounds": 3},
        created_at=now,
        updated_at=now,
    )
    round_state = TuningRound(round_number=0, status="running_backtests")
    session.rounds = [round_state]

    test_cases = [
        {
            "stock_code": "600519",
            "label": "白酒",
            "start_date": "2024-01-01",
            "end_date": "2024-02-01",
        },
        {
            "stock_code": "601919",
            "label": "航运",
            "start_date": "2024-01-01",
            "end_date": "2024-02-01",
        },
    ]

    event_order = []

    class _FakeOrchestrator:
        def _run_single_backtest(self, test_case, _prompt):
            stock_code = test_case["stock_code"]
            if stock_code == "600519":
                time.sleep(0.20)
                event_order.append("backtest_done_0")
                return {
                    "success": True,
                    "metrics": {"total_return": 4.0, "max_drawdown": -3.0},
                    "total_return": 4.0,
                    "buy_and_hold_return": 2.0,
                    "max_drawdown": -3.0,
                    "step_records": [],
                    "step_io_index": {},
                    "detailed_metrics": {},
                    "prompt_snapshot": {},
                }
            time.sleep(0.02)
            event_order.append("backtest_done_1")
            return {
                "success": True,
                "metrics": {"total_return": 1.0, "max_drawdown": -4.0},
                "total_return": 1.0,
                "buy_and_hold_return": 1.2,
                "max_drawdown": -4.0,
                "step_records": [],
                "step_io_index": {},
                "detailed_metrics": {},
                "prompt_snapshot": {},
            }

    judge_client = MagicMock()
    judge_client.max_tool_iterations = 5

    def _case_analysis_side_effect(**kwargs):
        case_index = kwargs["case_index"]
        event_order.append(f"judge_{case_index}")
        case = kwargs["case_result"]["test_case"]
        return {
            "analysis": f"case{case_index} ok",
            "case_summary": {
                "stock_code": case.get("stock_code", ""),
                "case_label": case.get("label", ""),
                "main_defects": [f"defect_{case_index}"],
            },
        }

    judge_client.call_case_analysis_with_tools.side_effect = _case_analysis_side_effect

    with patch("backend.tune_process.update_tuning_state"), patch(
        "backend.tune_process.stop_requested", return_value=False
    ), patch("streaming.event_bus.get_event_bus", return_value=MagicMock()):
        failed_cases = tune_process._run_case_pipeline_parallel_sync(
            session=session,
            round_state=round_state,
            test_cases=test_cases,
            system_prompt="base prompt",
            orchestrator=_FakeOrchestrator(),
            weights=ScoringWeights(),
            max_rounds=3,
            case_parallelism=2,
            enable_case_judge=True,
            judge_client=judge_client,
            current_prompt="base prompt",
        )

    assert failed_cases == []
    assert len(round_state.backtest_results) == 2
    assert all(item.status == "completed" for item in round_state.backtest_results)
    assert len(round_state.judge_case_analyses) == 2
    assert [item["case_index"] for item in round_state.judge_case_analyses] == [0, 1]
    assert judge_client.call_case_analysis_with_tools.call_count == 2
    # Case#2 finishes first; its judge should run before case#1 backtest finishes.
    assert event_order.index("backtest_done_1") < event_order.index("judge_1")
    assert event_order.index("judge_1") < event_order.index("backtest_done_0")


def test_final_judge_multi_strategy_selects_best_prompt_by_avg_composite_score():
    now = datetime.now().isoformat()
    session = TuningSession(
        session_id="judge-multi-strategy-001",
        config={"max_rounds": 3},
        created_at=now,
        updated_at=now,
    )
    round_state = _build_round_with_cases()
    round_state.round_number = 1
    round_state.avg_composite_score = 0.20
    round_state.avg_excess_return = 1.0
    round_state.avg_absolute_return = 3.0
    round_state.avg_max_drawdown = -5.0
    round_state.judge_case_analyses = [
        {
            "case_index": 0,
            "stock_code": "600519",
            "status": "completed",
            "analysis": "case0",
            "case_summary": {"main_defects": ["d0"]},
        },
        {
            "case_index": 1,
            "stock_code": "601919",
            "status": "completed",
            "analysis": "case1",
            "case_summary": {"main_defects": ["d1"]},
        },
    ]
    session.rounds = [TuningRound(round_number=0), round_state]

    class _SeedJudgeClient:
        config = {"api_base_url": "http://fake", "api_key": "x", "model": "fake"}

    class _FakeJudgeClient:
        def __init__(self, _config):
            self.max_tool_iterations = 5

        def call_with_tools(self, **kwargs):
            extra_context = kwargs.get("extra_context", "")
            if "style_id: disruptive" in extra_context:
                return {"analysis": "disruptive", "new_prompt": "prompt_disruptive"}
            if "style_id: conservative" in extra_context:
                return {"analysis": "conservative", "new_prompt": "prompt_conservative"}
            if "style_id: threshold_only" in extra_context:
                return {"analysis": "threshold_only", "new_prompt": "prompt_threshold"}
            if "style_id: conflict_simplify" in extra_context:
                return {"analysis": "conflict_simplify", "new_prompt": "prompt_conflict"}
            return {"analysis": "unknown", "new_prompt": ""}

    def _backtest_side_effect(**kwargs):
        style_id_raw = kwargs["style_id"]
        style_id = style_id_raw.split("::")[-1]
        summary_by_style = {
            "disruptive": {
                "avg_composite_score": 0.25,
                "avg_excess_return": 1.5,
                "avg_absolute_return": 3.3,
                "avg_max_drawdown": -4.8,
            },
            "conservative": {
                "avg_composite_score": 0.28,
                "avg_excess_return": 1.7,
                "avg_absolute_return": 3.4,
                "avg_max_drawdown": -4.7,
            },
            "threshold_only": {
                "avg_composite_score": 0.24,
                "avg_excess_return": 1.1,
                "avg_absolute_return": 3.1,
                "avg_max_drawdown": -4.9,
            },
            "conflict_simplify": {
                "avg_composite_score": 0.27,
                "avg_excess_return": 1.6,
                "avg_absolute_return": 3.2,
                "avg_max_drawdown": -4.75,
            },
        }
        return {
            "cancelled": False,
            "summary": summary_by_style[style_id],
            "completed_cases": 2,
            "failed_cases": 0,
            "results": [
                {
                    "test_case": {"stock_code": "600519"},
                    "status": "completed",
                    "metrics": {"total_return": 1.0},
                    "total_return": 1.0,
                    "buy_and_hold_return": 0.5,
                    "excess_return": 0.5,
                    "max_drawdown": -1.0,
                    "composite_score": 0.1,
                    "step_records": [{"step": 1}],
                    "step_io_index": {},
                    "detailed_metrics": {},
                    "prompt_snapshot": {},
                    "error": None,
                },
                {
                    "test_case": {"stock_code": "601919"},
                    "status": "completed",
                    "metrics": {"total_return": 2.0},
                    "total_return": 2.0,
                    "buy_and_hold_return": 1.0,
                    "excess_return": 1.0,
                    "max_drawdown": -2.0,
                    "composite_score": 0.2,
                    "step_records": [{"step": 2}],
                    "step_io_index": {},
                    "detailed_metrics": {},
                    "prompt_snapshot": {},
                    "error": None,
                },
            ],
        }

    fake_event_bus = MagicMock()
    with patch("backend.tune_process.update_tuning_state"), patch(
        "backend.tune_process.stop_requested", return_value=False
    ), patch(
        "backend.tune_process.JudgeLLMClient", _FakeJudgeClient
    ), patch(
        "backend.tune_process._run_backtests_for_prompt_parallel",
        side_effect=_backtest_side_effect,
    ), patch(
        "streaming.event_bus.get_event_bus", return_value=fake_event_bus
    ):
        new_prompt = tune_process._run_final_judge_multi_strategy_sync(
            session=session,
            round_state=round_state,
            current_prompt="base prompt",
            judge_client=_SeedJudgeClient(),
            weights=ScoringWeights(),
            max_rounds=3,
            orchestrator=MagicMock(),
            test_cases=[{"stock_code": "600519"}, {"stock_code": "601919"}],
            case_parallelism=4,
        )

    assert new_prompt == "prompt_conservative"
    assert round_state.judge_suggested_prompt == "prompt_conservative"
    assert round_state.judge_strategy_winner["style_id"] == "conservative"
    assert round_state.judge_strategy_winner["status"] == "completed"
    assert round_state.judge_strategy_winner["improved_over_baseline"] is True
    assert len(round_state.judge_strategy_results) == 4
    assert len(session.carryover_seeds) == 2
    assert all("new_prompt" not in row for row in round_state.judge_strategy_results)
    assert (
        round_state.judge_strategy_winner["delta_vs_baseline"]["avg_composite_score"]
        == 0.08
    )
    assert any(
        call.args[1] == "judge_strategy_summary" for call in fake_event_bus.publish.call_args_list
    )


def test_final_judge_multi_strategy_no_improve_keeps_current_prompt_and_increments_streak():
    now = datetime.now().isoformat()
    session = TuningSession(
        session_id="judge-multi-strategy-no-improve-001",
        config={"max_rounds": 3},
        created_at=now,
        updated_at=now,
    )
    round_state = _build_round_with_cases()
    round_state.round_number = 1
    round_state.avg_composite_score = 0.30
    round_state.avg_excess_return = 1.0
    round_state.avg_absolute_return = 3.0
    round_state.avg_max_drawdown = -5.0
    round_state.judge_case_analyses = [
        {"case_index": 0, "stock_code": "600519", "status": "completed", "analysis": "case0", "case_summary": {"main_defects": ["d0"]}},
        {"case_index": 1, "stock_code": "601919", "status": "completed", "analysis": "case1", "case_summary": {"main_defects": ["d1"]}},
    ]
    session.rounds = [TuningRound(round_number=0), round_state]
    session.no_improve_streak = 1

    class _SeedJudgeClient:
        config = {"api_base_url": "http://fake", "api_key": "x", "model": "fake"}

    class _FakeJudgeClient:
        def __init__(self, _config):
            self.max_tool_iterations = 5

        def call_with_tools(self, **kwargs):
            extra_context = kwargs.get("extra_context", "")
            if "style_id: disruptive" in extra_context:
                return {"analysis": "disruptive", "new_prompt": "p1"}
            if "style_id: conservative" in extra_context:
                return {"analysis": "conservative", "new_prompt": "p2"}
            if "style_id: threshold_only" in extra_context:
                return {"analysis": "threshold_only", "new_prompt": "p3"}
            if "style_id: conflict_simplify" in extra_context:
                return {"analysis": "conflict_simplify", "new_prompt": "p4"}
            return {"analysis": "unknown", "new_prompt": ""}

    def _backtest_side_effect(**kwargs):
        style_id = kwargs["style_id"].split("::")[-1]
        summary_by_style = {
            "disruptive": {"avg_composite_score": 0.28, "avg_excess_return": 1.2, "avg_absolute_return": 3.2, "avg_max_drawdown": -4.8},
            "conservative": {"avg_composite_score": 0.29, "avg_excess_return": 1.3, "avg_absolute_return": 3.3, "avg_max_drawdown": -4.7},
            "threshold_only": {"avg_composite_score": 0.27, "avg_excess_return": 1.1, "avg_absolute_return": 3.1, "avg_max_drawdown": -4.9},
            "conflict_simplify": {"avg_composite_score": 0.285, "avg_excess_return": 1.25, "avg_absolute_return": 3.15, "avg_max_drawdown": -4.75},
        }
        return {
            "cancelled": False,
            "summary": summary_by_style[style_id],
            "completed_cases": 2,
            "failed_cases": 0,
            "results": [],
        }

    with patch("backend.tune_process.update_tuning_state"), patch(
        "backend.tune_process.stop_requested", return_value=False
    ), patch(
        "backend.tune_process.JudgeLLMClient", _FakeJudgeClient
    ), patch(
        "backend.tune_process._run_backtests_for_prompt_parallel",
        side_effect=_backtest_side_effect,
    ), patch(
        "streaming.event_bus.get_event_bus", return_value=MagicMock()
    ):
        new_prompt = tune_process._run_final_judge_multi_strategy_sync(
            session=session,
            round_state=round_state,
            current_prompt="base prompt",
            judge_client=_SeedJudgeClient(),
            weights=ScoringWeights(),
            max_rounds=3,
            orchestrator=MagicMock(),
            test_cases=[{"stock_code": "600519"}, {"stock_code": "601919"}],
            case_parallelism=4,
        )

    assert new_prompt == "base prompt"
    assert round_state.judge_suggested_prompt == ""
    assert round_state.judge_strategy_winner["improved_over_baseline"] is False
    assert session.no_improve_streak == 2
    assert session.carryover_seeds == []


def test_final_judge_multi_strategy_uses_two_seeds_and_expands_to_8_candidates():
    now = datetime.now().isoformat()
    session = TuningSession(
        session_id="judge-multi-strategy-two-seed-001",
        config={"max_rounds": 3},
        created_at=now,
        updated_at=now,
    )
    session.carryover_seeds = [
        {"seed_rank": 1, "prompt": "seed_prompt_1", "prompt_hash": "h1", "source_round": 0},
        {"seed_rank": 2, "prompt": "seed_prompt_2", "prompt_hash": "h2", "source_round": 0},
    ]
    round_state = _build_round_with_cases()
    round_state.round_number = 1
    round_state.avg_composite_score = 0.20
    round_state.judge_case_analyses = [
        {"case_index": 0, "stock_code": "600519", "status": "completed", "analysis": "case0", "case_summary": {"main_defects": ["d0"]}},
        {"case_index": 1, "stock_code": "601919", "status": "completed", "analysis": "case1", "case_summary": {"main_defects": ["d1"]}},
    ]
    session.rounds = [TuningRound(round_number=0), round_state]

    class _SeedJudgeClient:
        config = {"api_base_url": "http://fake", "api_key": "x", "model": "fake"}

    class _FakeJudgeClient:
        def __init__(self, _config):
            self.max_tool_iterations = 5

        def call_with_tools(self, **kwargs):
            prompt = kwargs.get("current_prompt", "")
            extra_context = kwargs.get("extra_context", "")
            style = "unknown"
            for sid in ["disruptive", "conservative", "threshold_only", "conflict_simplify"]:
                if f"style_id: {sid}" in extra_context:
                    style = sid
                    break
            return {"analysis": f"{prompt}-{style}", "new_prompt": f"{prompt}_{style}"}

    backtest_calls = []

    def _backtest_side_effect(**kwargs):
        backtest_calls.append(kwargs["style_id"])
        return {
            "cancelled": False,
            "summary": {
                "avg_composite_score": 0.31,
                "avg_excess_return": 1.4,
                "avg_absolute_return": 3.4,
                "avg_max_drawdown": -4.6,
            },
            "completed_cases": 2,
            "failed_cases": 0,
            "results": [],
        }

    with patch("backend.tune_process.update_tuning_state"), patch(
        "backend.tune_process.stop_requested", return_value=False
    ), patch(
        "backend.tune_process.JudgeLLMClient", _FakeJudgeClient
    ), patch(
        "backend.tune_process._run_backtests_for_prompt_parallel",
        side_effect=_backtest_side_effect,
    ), patch(
        "streaming.event_bus.get_event_bus", return_value=MagicMock()
    ):
        _ = tune_process._run_final_judge_multi_strategy_sync(
            session=session,
            round_state=round_state,
            current_prompt="base prompt",
            judge_client=_SeedJudgeClient(),
            weights=ScoringWeights(),
            max_rounds=3,
            orchestrator=MagicMock(),
            test_cases=[{"stock_code": "600519"}, {"stock_code": "601919"}],
            case_parallelism=4,
        )

    assert len(backtest_calls) == 8
    assert round_state.candidate_pool_size == 8
    assert len(round_state.judge_strategy_results) == 8
