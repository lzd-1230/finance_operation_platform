"""
Standalone tuning script that runs as a separate process.

This isolates all LLM API calls (OpenAI SDK) from the FastAPI event loop,
preventing GIL contention from blocking HTTP request handling.

Mirrors the pattern established by train_process.py:
- File-based state communication via tuning_state/{session_id}.json
- Stop signal via tuning_state/{session_id}.stop
- Parent process polls state file and broadcasts via WebSocket
"""

import os
import sys
import json
import time
import argparse
import logging
import hashlib
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from training.state_io import (
    atomic_write_json,
    clear_stop_signal,
    is_stop_requested,
)
from prompt_tuning.models import (
    TuningSession,
    TuningRound,
    BacktestCaseResult,
    ScoringWeights,
)
from prompt_tuning.scoring import compute_composite_score, compute_round_averages
from prompt_tuning.judge import JudgeLLMClient
from prompt_tuning.final_context import (
    build_case_summary_context as build_final_judge_case_context,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("tune_process")

STATE_DIR = Path("./tuning_state")
_PUSH_OUTPUT_URL = ""
_BRIDGED_EVENT_TYPES = {
    "backtest_start",
    "backtest_complete",
    "judging",
    "judging_case_start",
    "judging_case_result",
    "judging_final",
    "judge_tool_intent",
    "judge_tool_call",
    "judge_tool_calls_complete",
    "judge_result",
    "round_complete",
    "completed",
    "error",
}


def update_tuning_state(session_id: str, session: TuningSession):
    """Write tuning session state to disk (atomic)."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state_file = STATE_DIR / f"{session_id}.json"
    # Persist compact snapshots to keep state files bounded during long runs.
    data = session.to_dict(view="compact")
    data["last_updated"] = datetime.now().isoformat()
    data["pid"] = os.getpid()
    atomic_write_json(state_file, data, indent=2)


def stop_requested(session_id: str) -> bool:
    """Check if stop has been requested via signal file."""
    return is_stop_requested(STATE_DIR, session_id)


def run_tuning(
    session_id: str,
    config_dict: dict,
    backtest_profile: dict,
    judge_config: dict,
    initial_prompt: str,
    push_output_url: str = "",
):
    """
    Run prompt tuning in this process (fully synchronous, no asyncio).

    Args:
        session_id: Unique session identifier
        config_dict: Session configuration dict
        backtest_profile: Resolved backtest LLM profile dict
        judge_config: Resolved judge LLM config dict
        initial_prompt: The initial system prompt to tune
    """
    logger.info(f"[{session_id}] Starting tuning process (pid={os.getpid()})...")
    clear_stop_signal(STATE_DIR, session_id)
    global _PUSH_OUTPUT_URL
    _PUSH_OUTPUT_URL = str(push_output_url or "").strip()

    now = datetime.now().isoformat()
    session = TuningSession(
        session_id=session_id,
        status="running",
        process_type="subprocess",
        pid=os.getpid(),
        cancel_requested=False,
        config=config_dict,
        rounds=[],
        current_round=0,
        best_round=-1,
        best_score=float("-inf"),
        best_prompt="",
        initial_prompt=initial_prompt,
        progress_detail="子进程已启动，准备执行...",
        overall_progress_percent=0.0,
        created_at=config_dict.get("created_at", now),
        updated_at=now,
    )
    update_tuning_state(session_id, session)

    test_cases = config_dict.get("test_cases", [])
    max_rounds = config_dict.get("max_rounds", 5)
    try:
        case_parallelism = int(config_dict.get("case_parallelism", 4))
    except (TypeError, ValueError):
        case_parallelism = 4
    case_parallelism = max(1, min(8, case_parallelism))
    weights = ScoringWeights(**config_dict.get("scoring_weights", {}))
    verbose = config_dict.get("verbose", False)

    from prompt_tuning.orchestrator import (
        TuningOrchestrator,
        _load_profile,
        _check_stock_data_exists,
    )

    try:
        logger.info(f"[{session_id}] Initializing Judge LLM client...")
        from prompt_tuning.models import JudgeLLMConfig as JudgeLLMConfigModel

        judge_config_obj = JudgeLLMConfigModel(
            profile_id=judge_config.get("profile_id"),
            api_base_url=judge_config.get("api_base_url", ""),
            api_key=judge_config.get("api_key", ""),
            model=judge_config.get("model", "Qwen3-Coder-Next"),
            temperature=judge_config.get("temperature", 0.3),
            max_tokens=judge_config.get("max_tokens", 262144),
        )
        judge_client = JudgeLLMClient(judge_config_obj)
        logger.info(
            f"[{session_id}] Judge client initialized: "
            f"api_base_url={judge_client.api_base_url}, model={judge_client.model}"
        )

        current_prompt = initial_prompt
        logger.info(
            f"[{session_id}] Initial prompt length: {len(current_prompt)} chars"
        )

        # Reuse orchestrator's helper methods without calling run()
        _temp_orchestrator = TuningOrchestrator(
            session=session,
            backtest_profile=backtest_profile,
            judge_config=judge_config,
            progress_callback=None,
        )
        from streaming.event_bus import get_event_bus

        event_bus = get_event_bus()

        for round_num in range(max_rounds):
            logger.info(
                f"[{session_id}] ===== Round {round_num + 1}/{max_rounds} ====="
            )

            if stop_requested(session_id):
                logger.info(f"[{session_id}] Stop requested at round {round_num + 1}")
                session.status = "cancelled"
                session.cancel_requested = True
                break

            round_state = TuningRound(
                round_number=round_num,
                system_prompt=current_prompt,
                baseline_prompt_hash=_hash_prompt(current_prompt),
                status="running_backtests",
            )
            session.current_round = round_num
            session.rounds.append(round_state)
            session.progress_detail = (
                f"第 {round_num + 1}/{max_rounds} 轮 - 开始回测..."
            )
            _update_progress(session, max_rounds, test_cases)
            update_tuning_state(session_id, session)

            enable_case_judge = round_num < max_rounds - 1
            failed_cases: List[Dict[str, Any]] = []
            reusable_seed = _select_active_seed_bundle(
                session=session,
                current_prompt=current_prompt,
                test_cases=test_cases,
            )
            if reusable_seed:
                round_state.baseline_source = "reused"
                round_state.backtest_results = _deserialize_backtest_results(
                    reusable_seed.get("backtest_results", [])
                )
                _update_round_averages(round_state)
                _publish_event(
                    event_bus,
                    session_id,
                    "baseline_reuse_hit",
                    {
                        "type": "baseline_reuse_hit",
                        "session_id": session_id,
                        "round": round_num,
                        "source_round": reusable_seed.get("source_round"),
                        "seed_rank": reusable_seed.get("seed_rank", 1),
                        "cases_count": len(round_state.backtest_results),
                        "timestamp": datetime.now().isoformat(),
                    },
                )
                if enable_case_judge:
                    failed_cases = _run_case_judge_only_for_existing_results_sync(
                        session=session,
                        round_state=round_state,
                        current_prompt=current_prompt,
                        judge_client=judge_client,
                        weights=weights,
                        max_rounds=max_rounds,
                    )
            else:
                round_state.baseline_source = "fresh_backtest"
                if session.carryover_seeds:
                    _publish_event(
                        event_bus,
                        session_id,
                        "baseline_reuse_miss",
                        {
                            "type": "baseline_reuse_miss",
                            "session_id": session_id,
                            "round": round_num,
                            "reason": "seed_missing_or_prompt_mismatch",
                            "timestamp": datetime.now().isoformat(),
                        },
                    )
                failed_cases = _run_case_pipeline_parallel_sync(
                    session=session,
                    round_state=round_state,
                    test_cases=test_cases,
                    system_prompt=current_prompt,
                    orchestrator=_temp_orchestrator,
                    weights=weights,
                    max_rounds=max_rounds,
                    case_parallelism=case_parallelism,
                    enable_case_judge=enable_case_judge,
                    judge_client=judge_client,
                    current_prompt=current_prompt,
                )

            if stop_requested(session_id):
                session.status = "cancelled"
                break

            # Phase 2: Compute averages
            averages = compute_round_averages(round_state.backtest_results)
            round_state.avg_composite_score = averages["avg_composite_score"]
            round_state.avg_excess_return = averages["avg_excess_return"]
            round_state.avg_absolute_return = averages["avg_absolute_return"]
            round_state.avg_max_drawdown = averages["avg_max_drawdown"]
            round_state.round_comparison_snapshot = (
                _temp_orchestrator._build_round_comparison_snapshot(round_state)
            )

            # Phase 3: Update best
            if round_state.avg_composite_score > session.best_score:
                session.best_score = round_state.avg_composite_score
                session.best_round = round_num
                session.best_prompt = current_prompt

            # Phase 3.5: 检测连续下降并可能回滚
            rollback_threshold = config_dict.get("rollback_threshold", 5)

            if round_num > 0:
                prev_round = session.rounds[round_num - 1]
                if round_state.avg_composite_score < prev_round.avg_composite_score:
                    session.consecutive_decline_count += 1
                    logger.info(
                        f"[{session_id}] Round {round_num + 1}: Score declined, consecutive_drops={session.consecutive_decline_count}"
                    )
                else:
                    session.consecutive_decline_count = 0
                    logger.info(
                        f"[{session_id}] Round {round_num + 1}: Score improved or stable, reset consecutive_drops"
                    )

            if (
                session.consecutive_decline_count >= rollback_threshold
                and session.best_prompt
            ):
                logger.warning(
                    f"[{session_id}] Rollback triggered: {session.consecutive_decline_count} consecutive declines >= threshold {rollback_threshold}"
                )
                current_prompt = session.best_prompt
                session.consecutive_decline_count = 0
                round_state.rollback_performed = True

                from streaming.event_bus import get_event_bus

                event_bus = get_event_bus()
                rollback_msg = {
                    "type": "rollback_performed",
                    "session_id": session_id,
                    "round": round_num,
                    "rollback_to_round": session.best_round,
                    "reason": f"连续{rollback_threshold}轮评分下降",
                }
                event_bus.publish(session_id, "rollback_performed", rollback_msg)

            if enable_case_judge:
                if stop_requested(session_id):
                    session.status = "cancelled"
                    session.cancel_requested = True
                    break

                if failed_cases:
                    _block_final_judge_with_failed_cases(
                        session=session,
                        round_state=round_state,
                        failed_cases=failed_cases,
                    )
                else:
                    current_prompt = _run_final_judge_sync(
                        session=session,
                        round_state=round_state,
                        current_prompt=current_prompt,
                        judge_client=judge_client,
                        weights=weights,
                        max_rounds=max_rounds,
                        orchestrator=_temp_orchestrator,
                        test_cases=test_cases,
                        case_parallelism=case_parallelism,
                    )

                if session.status == "cancelled":
                    break

                if session.no_improve_streak >= 3:
                    session.early_stop_reason = (
                        "连续3轮候选Prompt未超过本轮基线Prompt，提前停止调优"
                    )
                    logger.info(
                        f"[{session_id}] Early stop triggered at round {round_num + 1}: {session.early_stop_reason}"
                    )
                    _publish_event(
                        event_bus,
                        session_id,
                        "early_stop_triggered",
                        {
                            "type": "early_stop_triggered",
                            "session_id": session_id,
                            "round": round_num,
                            "no_improve_streak": session.no_improve_streak,
                            "reason": session.early_stop_reason,
                            "timestamp": datetime.now().isoformat(),
                        },
                    )
                    break

            round_state.status = "completed"
            _update_progress(session, max_rounds, test_cases)
            update_tuning_state(session_id, session)

        if session.status != "cancelled":
            logger.info(
                f"[{session_id}] Session completed. "
                f"Best round: {session.best_round}, Best score: {session.best_score:.4f}"
            )
            session.status = "completed"

        session.overall_progress_percent = 100.0
        session.progress_detail = (
            "调优完成" if session.status == "completed" else "调优已取消"
        )
        session.updated_at = datetime.now().isoformat()
        update_tuning_state(session_id, session)

    except Exception as e:
        logger.error(f"[{session_id}] Session failed: {e}", exc_info=True)
        session.status = "failed"
        session.error_message = str(e)
        session.updated_at = datetime.now().isoformat()
        update_tuning_state(session_id, session)


def _update_round_averages(round_state: TuningRound):
    """Refresh round averages from current backtest results."""
    averages = compute_round_averages(round_state.backtest_results)
    round_state.avg_composite_score = averages["avg_composite_score"]
    round_state.avg_excess_return = averages["avg_excess_return"]
    round_state.avg_absolute_return = averages["avg_absolute_return"]
    round_state.avg_max_drawdown = averages["avg_max_drawdown"]


def _hash_prompt(prompt: str) -> str:
    text = str(prompt or "")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _serialize_backtest_results(
    results: List[BacktestCaseResult],
    *,
    include_details: bool = True,
) -> List[Dict[str, Any]]:
    return [item.to_dict(include_details=include_details) for item in (results or [])]


def _deserialize_backtest_results(
    rows: List[Dict[str, Any]],
) -> List[BacktestCaseResult]:
    if not isinstance(rows, list):
        return []
    parsed: List[BacktestCaseResult] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        parsed.append(BacktestCaseResult.from_dict(row))
    return parsed


def _select_active_seed_bundle(
    session: TuningSession,
    current_prompt: str,
    test_cases: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Get reusable winner bundle for current prompt if available."""
    seeds = session.carryover_seeds if isinstance(session.carryover_seeds, list) else []
    if not seeds:
        return None
    winner = next((s for s in seeds if int(s.get("seed_rank", 999)) == 1), None)
    if not isinstance(winner, dict):
        return None
    if str(winner.get("prompt_hash", "")) != _hash_prompt(current_prompt):
        return None
    results = winner.get("backtest_results")
    if not isinstance(results, list) or not results:
        return None
    if len(results) != len(test_cases):
        return None
    return winner


def _apply_backtest_result(
    result: BacktestCaseResult,
    backtest_result: Dict[str, Any],
    weights: ScoringWeights,
):
    """Apply raw backtest output onto round case result dataclass."""
    if backtest_result.get("success"):
        result.status = "completed"
        result.metrics = backtest_result.get("metrics", {})
        result.total_return = backtest_result.get("total_return", 0.0)
        result.buy_and_hold_return = backtest_result.get("buy_and_hold_return", 0.0)
        result.excess_return = result.total_return - result.buy_and_hold_return
        result.max_drawdown = backtest_result.get("max_drawdown", 0.0)
        result.composite_score = compute_composite_score(
            result.metrics,
            result.buy_and_hold_return,
            weights,
        )
        result.step_records = backtest_result.get("step_records", [])
        result.step_io_index = backtest_result.get("step_io_index", {})
        result.detailed_metrics = backtest_result.get("detailed_metrics", {})
        result.prompt_snapshot = backtest_result.get("prompt_snapshot", {})
        result.error = None
    else:
        result.status = "failed"
        result.error = backtest_result.get("error", "Unknown error")


def _run_single_case_judge_sync(
    session: TuningSession,
    round_state: TuningRound,
    current_prompt: str,
    judge_client: JudgeLLMClient,
    weights: ScoringWeights,
    max_rounds: int,
    total_cases: int,
    case_index: int,
    case_result: BacktestCaseResult,
    event_bus,
) -> Dict[str, Any]:
    """Run judge analysis for one case and return persisted case entry."""
    session_id = session.session_id
    round_num = round_state.round_number
    stock_code = str(case_result.test_case.get("stock_code", "")).strip()
    case_label = str(case_result.test_case.get("label", "")).strip()
    started_at = datetime.now().isoformat()

    session.progress_detail = (
        f"第 {round_num + 1}/{max_rounds} 轮 - Judge分案分析 "
        f"{case_index + 1}/{total_cases}"
        f"{f' ({stock_code})' if stock_code else ''}"
    )
    session.updated_at = started_at
    update_tuning_state(session_id, session)

    _publish_event(
        event_bus,
        session_id,
        "judging_case_start",
        {
            "type": "judging_case_start",
            "session_id": session_id,
            "round": round_num,
            "phase": "case",
            "case_index": case_index,
            "total_cases": total_cases,
            "stock_code": stock_code,
            "label": case_label,
            "timestamp": started_at,
        },
    )

    case_tool_calls: List[Dict[str, Any]] = []

    def on_case_tool_intent(intent_info):
        timestamp = intent_info.get("timestamp") or datetime.now().isoformat()
        planned_tools = intent_info.get("planned_tools") or []
        timeline_entry = {
            "type": "intent",
            "phase": "case",
            "case_index": case_index,
            "stock_code": stock_code,
            "iteration": intent_info.get("iteration"),
            "assistant_pre_tool_text": intent_info.get("assistant_pre_tool_text", ""),
            "planned_tools": planned_tools,
            "planned_tool_names": [
                row.get("tool") for row in planned_tools if isinstance(row, dict)
            ],
            "timestamp": timestamp,
        }
        round_state.judge_tool_timeline.append(timeline_entry)
        _publish_event(
            event_bus,
            session_id,
            "judge_tool_intent",
            {
                "type": "judge_tool_intent",
                "session_id": session_id,
                "round": round_num,
                "phase": "case",
                "case_index": case_index,
                "stock_code": stock_code,
                "iteration": intent_info.get("iteration"),
                "assistant_pre_tool_text": intent_info.get("assistant_pre_tool_text", ""),
                "planned_tools": planned_tools,
                "timestamp": timestamp,
            },
        )

    def on_case_tool_call(tool_info):
        timestamp = datetime.now().isoformat()
        record = {
            "tool": tool_info.get("tool"),
            "arguments": tool_info.get("arguments"),
            "result_summary": _summarize_tool_result(tool_info.get("result")),
            "has_error": bool(tool_info.get("error")),
            "error": tool_info.get("error"),
            "phase": "case",
            "case_index": case_index,
            "stock_code": stock_code,
            "iteration": tool_info.get("iteration"),
            "tool_call_id": tool_info.get("tool_call_id"),
            "assistant_pre_tool_text": tool_info.get("assistant_pre_tool_text", ""),
            "candidate_steps": tool_info.get("candidate_steps", []),
            "called_get_step_details": bool(tool_info.get("called_get_step_details")),
            "latency_ms": tool_info.get("latency_ms"),
            "result_size_bytes": tool_info.get("result_size_bytes"),
            "timestamp": timestamp,
        }
        case_tool_calls.append(record)
        round_state.judge_tool_timeline.append({"type": "tool_call", **record})
        _publish_event(
            event_bus,
            session_id,
            "judge_tool_call",
            {
                "type": "judge_tool_call",
                "session_id": session_id,
                "round": round_num,
                "phase": "case",
                "case_index": case_index,
                "stock_code": stock_code,
                **record,
                "tool_calls_count": len(case_tool_calls),
            },
        )

    case_judge_result = judge_client.call_case_analysis_with_tools(
        current_prompt=current_prompt,
        current_round=round_state,
        case_result=case_result.to_dict(include_details=False),
        weights=weights,
        session_id=session_id,
        round_number=round_num,
        case_index=case_index,
        tools=None,
        tool_choice="auto",
        max_tool_iterations=getattr(judge_client, "max_tool_iterations", 10),
        max_retries=3,
        on_tool_call=on_case_tool_call,
        on_tool_intent=on_case_tool_intent,
    )

    failure_type = _resolve_case_failure_type(case_judge_result)
    case_failed = bool(failure_type)
    case_debug = case_judge_result.get("judge_debug", {}) or {}
    if case_failed and isinstance(case_debug, dict) and not case_debug.get("failure_type"):
        case_debug = dict(case_debug)
        case_debug["failure_type"] = failure_type

    success_calls = sum(1 for call in case_tool_calls if not call.get("has_error"))
    failed_calls = len(case_tool_calls) - success_calls
    case_entry = {
        "case_index": case_index,
        "stock_code": stock_code,
        "case_label": case_label,
        "status": "failed" if case_failed else "completed",
        "failure_type": failure_type,
        "analysis": case_judge_result.get("analysis", ""),
        "case_summary": case_judge_result.get("case_summary", {}),
        "judge_tool_calls": case_tool_calls,
        "judge_tool_calls_count": len(case_tool_calls),
        "judge_tool_calls_summary": {
            "success_calls": success_calls,
            "failed_calls": failed_calls,
            "total_calls": len(case_tool_calls),
        },
        "judge_debug": case_debug,
        "timestamp": datetime.now().isoformat(),
    }

    decision_summary = (
        case_debug.get("tool_trace_summary", {}) if isinstance(case_debug, dict) else {}
    )
    if case_tool_calls:
        round_state.judge_tool_timeline.append(
            {
                "type": "tool_calls_complete",
                "phase": "case",
                "case_index": case_index,
                "stock_code": stock_code,
                "total_calls": len(case_tool_calls),
                "summary": case_entry["judge_tool_calls_summary"],
                "decision_summary": decision_summary,
                "timestamp": datetime.now().isoformat(),
            }
        )
        _publish_event(
            event_bus,
            session_id,
            "judge_tool_calls_complete",
            {
                "type": "judge_tool_calls_complete",
                "session_id": session_id,
                "round": round_num,
                "phase": "case",
                "case_index": case_index,
                "stock_code": stock_code,
                "tool_calls": case_tool_calls,
                "total_calls": len(case_tool_calls),
                "summary": case_entry["judge_tool_calls_summary"],
                "decision_summary": decision_summary,
            },
        )

    _publish_event(
        event_bus,
        session_id,
        "judging_case_result",
        {
            "type": "judging_case_result",
            "session_id": session_id,
            "round": round_num,
            "phase": "case",
            "case_index": case_index,
            "total_cases": total_cases,
            "stock_code": stock_code,
            "label": case_label,
            "status": case_entry["status"],
            "analysis": case_entry["analysis"],
            "case_summary": case_entry["case_summary"],
            "has_error": case_failed,
            "error": failure_type if case_failed else None,
            "timestamp": datetime.now().isoformat(),
        },
    )

    update_tuning_state(session_id, session)
    return case_entry


def _collect_failed_cases(case_analyses: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collect failed case-analysis rows from persisted case summaries."""
    failed_cases: List[Dict[str, Any]] = []
    for item in case_analyses:
        status = str(item.get("status", "")).strip().lower()
        failure_type = str(item.get("failure_type") or "").strip()
        if status == "failed" or failure_type:
            failed_cases.append(
                {
                    "case_index": int(item.get("case_index", 0)),
                    "stock_code": str(item.get("stock_code", "")),
                    "failure_type": failure_type or "case_analysis_unknown_failure",
                }
            )
    failed_cases.sort(key=lambda row: row["case_index"])
    return failed_cases


def _block_final_judge_with_failed_cases(
    session: TuningSession,
    round_state: TuningRound,
    failed_cases: List[Dict[str, Any]],
):
    """Persist block state when any case analysis fails."""
    from streaming.event_bus import get_event_bus

    session_id = session.session_id
    round_num = round_state.round_number
    fail_text = "；".join(
        f"case#{item['case_index'] + 1}({item['stock_code']})={item['failure_type']}"
        for item in failed_cases
    )
    round_state.judge_analysis = (
        "Judge 分案分析失败，已阻断本轮总评与Prompt更新。"
        f"失败用例: {fail_text}"
    )
    round_state.judge_suggested_prompt = ""
    round_state.judge_strategy_baseline = {}
    round_state.judge_strategy_results = []
    round_state.judge_strategy_winner = {}
    round_state.judge_debug = {
        "failure_type": "case_analysis_blocked",
        "failed_cases": failed_cases,
        "timestamp": datetime.now().isoformat(),
    }
    logger.warning(
        f"[{session_id}] Round {round_num + 1}: blocked final synthesis due to failed case analyses: {fail_text}"
    )
    _publish_event(
        get_event_bus(),
        session_id,
        "error",
        {
            "type": "error",
            "session_id": session_id,
            "round": round_num,
            "message": "分案分析存在失败，已阻断本轮总评和Prompt更新",
            "failed_cases": failed_cases,
            "phase": "case",
            "timestamp": datetime.now().isoformat(),
        },
    )
    update_tuning_state(session_id, session)


def _run_case_pipeline_parallel_sync(
    session: TuningSession,
    round_state: TuningRound,
    test_cases: list,
    system_prompt: str,
    orchestrator: "TuningOrchestrator",
    weights: ScoringWeights,
    max_rounds: int,
    case_parallelism: int,
    enable_case_judge: bool,
    judge_client: JudgeLLMClient,
    current_prompt: str,
) -> List[Dict[str, Any]]:
    """Run backtests in parallel and trigger case judge immediately per completed case."""
    from streaming.event_bus import get_event_bus

    session_id = session.session_id
    round_num = round_state.round_number
    total_cases = len(test_cases)
    event_bus = get_event_bus()
    if total_cases <= 0:
        return []

    round_state.backtest_results = [
        BacktestCaseResult(test_case=tc, status="pending") for tc in test_cases
    ]
    _update_round_averages(round_state)
    if enable_case_judge:
        round_state.status = "judging"
        round_state.judge_case_analyses = []
        round_state.judge_tool_calls = []
        round_state.judge_final_tool_calls = []
        round_state.judge_strategy_baseline = {}
        round_state.judge_strategy_results = []
        round_state.judge_strategy_winner = {}
        round_state.judge_debug = {}
        if not isinstance(round_state.judge_tool_timeline, list):
            round_state.judge_tool_timeline = []
        phase_ts = datetime.now().isoformat()
        session.progress_detail = (
            f"第 {round_num + 1}/{max_rounds} 轮 - 回测与Judge分案并行中..."
        )
        session.updated_at = phase_ts
        _update_progress(session, max_rounds, test_cases)
        update_tuning_state(session_id, session)
        _publish_event(
            event_bus,
            session_id,
            "judging",
            {
                "type": "judging",
                "session_id": session_id,
                "round": round_num,
                "phase": "case",
                "total_cases": total_cases,
                "timestamp": phase_ts,
            },
        )

    max_workers = max(1, min(case_parallelism, total_cases))
    futures_to_idx: Dict[Any, int] = {}
    cancelled = False
    executor = ThreadPoolExecutor(max_workers=max_workers)
    try:
        for idx, tc in enumerate(test_cases):
            if stop_requested(session_id):
                cancelled = True
                break

            result = round_state.backtest_results[idx]
            result.status = "running"
            session.progress_detail = (
                f"第 {round_num + 1}/{max_rounds} 轮 - "
                f"回测 {idx + 1}/{total_cases}: {tc['stock_code']} "
                f"({tc['start_date']} ~ {tc['end_date']})"
            )
            session.updated_at = datetime.now().isoformat()
            _update_progress(session, max_rounds, test_cases)
            update_tuning_state(session_id, session)
            _publish_event(
                event_bus,
                session_id,
                "backtest_start",
                {
                    "type": "backtest_start",
                    "session_id": session_id,
                    "round": round_num,
                    "case_index": idx,
                    "total_cases": total_cases,
                    "stock_code": tc["stock_code"],
                    "status": "running",
                    "timestamp": datetime.now().isoformat(),
                },
            )
            future = executor.submit(orchestrator._run_single_backtest, tc, system_prompt)
            futures_to_idx[future] = idx

        if cancelled:
            session.status = "cancelled"
            session.cancel_requested = True
            session.progress_detail = "调优已取消"
            session.updated_at = datetime.now().isoformat()
            update_tuning_state(session_id, session)
            return []

        for future in as_completed(list(futures_to_idx.keys())):
            idx = futures_to_idx[future]
            tc = test_cases[idx]
            result = round_state.backtest_results[idx]

            if stop_requested(session_id):
                cancelled = True
                session.status = "cancelled"
                session.cancel_requested = True
                session.progress_detail = "调优已取消"
                session.updated_at = datetime.now().isoformat()
                update_tuning_state(session_id, session)
                break

            try:
                backtest_result = future.result()
            except Exception as exc:
                logger.error(
                    f"[{session_id}] Backtest future failed for case {idx + 1}/{total_cases}: {exc}",
                    exc_info=True,
                )
                backtest_result = {
                    "success": False,
                    "error": f"Backtest execution exception: {exc}",
                }

            _apply_backtest_result(result, backtest_result, weights)
            _update_round_averages(round_state)
            _update_progress(session, max_rounds, test_cases)
            update_tuning_state(session_id, session)

            _publish_event(
                event_bus,
                session_id,
                "backtest_complete",
                {
                    "type": "backtest_complete",
                    "session_id": session_id,
                    "round": round_num,
                    "case_index": idx,
                    "total_cases": total_cases,
                    "status": result.status,
                    "metrics": result.metrics if result.status == "completed" else None,
                    "error": result.error if result.status == "failed" else None,
                    "timestamp": datetime.now().isoformat(),
                },
            )

            if enable_case_judge:
                case_entry = _run_single_case_judge_sync(
                    session=session,
                    round_state=round_state,
                    current_prompt=current_prompt,
                    judge_client=judge_client,
                    weights=weights,
                    max_rounds=max_rounds,
                    total_cases=total_cases,
                    case_index=idx,
                    case_result=result,
                    event_bus=event_bus,
                )
                round_state.judge_case_analyses.append(case_entry)

        if enable_case_judge:
            round_state.judge_case_analyses.sort(
                key=lambda row: int(row.get("case_index", 0))
            )

        _update_round_averages(round_state)
        return _collect_failed_cases(round_state.judge_case_analyses)
    finally:
        if cancelled or session.status == "cancelled":
            for pending in futures_to_idx:
                pending.cancel()
            executor.shutdown(wait=False, cancel_futures=True)
        else:
            executor.shutdown(wait=True)


def _run_case_judge_only_for_existing_results_sync(
    session: TuningSession,
    round_state: TuningRound,
    current_prompt: str,
    judge_client: JudgeLLMClient,
    weights: ScoringWeights,
    max_rounds: int,
) -> List[Dict[str, Any]]:
    """Run case-judge only, using precomputed backtest results from reused baseline."""
    from streaming.event_bus import get_event_bus

    session_id = session.session_id
    round_num = round_state.round_number
    total_cases = len(round_state.backtest_results)
    event_bus = get_event_bus()
    if total_cases <= 0:
        return []

    round_state.status = "judging"
    round_state.judge_case_analyses = []
    round_state.judge_tool_calls = []
    round_state.judge_final_tool_calls = []
    round_state.judge_strategy_baseline = {}
    round_state.judge_strategy_results = []
    round_state.judge_strategy_winner = {}
    round_state.judge_debug = {}
    if not isinstance(round_state.judge_tool_timeline, list):
        round_state.judge_tool_timeline = []

    phase_ts = datetime.now().isoformat()
    session.progress_detail = (
        f"第 {round_num + 1}/{max_rounds} 轮 - 复用回测结果，Judge分案分析中..."
    )
    session.updated_at = phase_ts
    _update_progress(session, max_rounds, [r.test_case for r in round_state.backtest_results])
    update_tuning_state(session_id, session)
    _publish_event(
        event_bus,
        session_id,
        "judging",
        {
            "type": "judging",
            "session_id": session_id,
            "round": round_num,
            "phase": "case",
            "total_cases": total_cases,
            "baseline_source": "reused",
            "timestamp": phase_ts,
        },
    )

    for idx, result in enumerate(round_state.backtest_results):
        if stop_requested(session_id):
            session.status = "cancelled"
            session.cancel_requested = True
            session.progress_detail = "调优已取消"
            session.updated_at = datetime.now().isoformat()
            update_tuning_state(session_id, session)
            return []

        case_entry = _run_single_case_judge_sync(
            session=session,
            round_state=round_state,
            current_prompt=current_prompt,
            judge_client=judge_client,
            weights=weights,
            max_rounds=max_rounds,
            total_cases=total_cases,
            case_index=idx,
            case_result=result,
            event_bus=event_bus,
        )
        round_state.judge_case_analyses.append(case_entry)
        update_tuning_state(session_id, session)

    round_state.judge_case_analyses.sort(key=lambda row: int(row.get("case_index", 0)))
    _update_round_averages(round_state)
    return _collect_failed_cases(round_state.judge_case_analyses)


def _run_final_judge_sync(
    session: TuningSession,
    round_state: TuningRound,
    current_prompt: str,
    judge_client: JudgeLLMClient,
    weights: ScoringWeights,
    max_rounds: int,
    orchestrator: "TuningOrchestrator",
    test_cases: List[Dict[str, Any]],
    case_parallelism: int,
) -> str:
    """Run final judge synthesis using multi-style generation + backtest selection."""
    return _run_final_judge_multi_strategy_sync(
        session=session,
        round_state=round_state,
        current_prompt=current_prompt,
        judge_client=judge_client,
        weights=weights,
        max_rounds=max_rounds,
        orchestrator=orchestrator,
        test_cases=test_cases,
        case_parallelism=case_parallelism,
    )

    # NOTE: legacy single-strategy flow kept below for backward compatibility
    # references during transition; it is unreachable due early-return.
    from streaming.event_bus import get_event_bus

    session_id = session.session_id
    round_num = round_state.round_number
    history_rounds = [r for r in session.rounds if r.round_number < round_num]
    event_bus = get_event_bus()

    session.progress_detail = f"第 {round_num + 1}/{max_rounds} 轮 - Judge汇总分析中..."
    session.updated_at = datetime.now().isoformat()
    update_tuning_state(session_id, session)

    _publish_event(
        event_bus,
        session_id,
        "judging_final",
        {
            "type": "judging_final",
            "session_id": session_id,
            "round": round_num,
            "phase": "final",
            "case_analyses_count": len(round_state.judge_case_analyses),
            "timestamp": datetime.now().isoformat(),
        },
    )
    _publish_event(
        event_bus,
        session_id,
        "judging",
        {
            "type": "judging",
            "session_id": session_id,
            "round": round_num,
            "phase": "final",
            "timestamp": datetime.now().isoformat(),
        },
    )

    final_tool_calls: List[Dict[str, Any]] = []
    extra_context = _build_case_summary_context(round_state)

    def on_final_tool_intent(intent_info):
        timestamp = intent_info.get("timestamp") or datetime.now().isoformat()
        planned_tools = intent_info.get("planned_tools") or []
        round_state.judge_tool_timeline.append(
            {
                "type": "intent",
                "phase": "final",
                "iteration": intent_info.get("iteration"),
                "assistant_pre_tool_text": intent_info.get("assistant_pre_tool_text", ""),
                "planned_tools": planned_tools,
                "planned_tool_names": [
                    row.get("tool") for row in planned_tools if isinstance(row, dict)
                ],
                "timestamp": timestamp,
            }
        )
        _publish_event(
            event_bus,
            session_id,
            "judge_tool_intent",
            {
                "type": "judge_tool_intent",
                "session_id": session_id,
                "round": round_num,
                "phase": "final",
                "iteration": intent_info.get("iteration"),
                "assistant_pre_tool_text": intent_info.get("assistant_pre_tool_text", ""),
                "planned_tools": planned_tools,
                "timestamp": timestamp,
            },
        )

    def on_final_tool_call(tool_info):
        timestamp = datetime.now().isoformat()
        record = {
            "tool": tool_info.get("tool"),
            "arguments": tool_info.get("arguments"),
            "result_summary": _summarize_tool_result(tool_info.get("result")),
            "has_error": bool(tool_info.get("error")),
            "error": tool_info.get("error"),
            "phase": "final",
            "iteration": tool_info.get("iteration"),
            "tool_call_id": tool_info.get("tool_call_id"),
            "assistant_pre_tool_text": tool_info.get("assistant_pre_tool_text", ""),
            "candidate_steps": tool_info.get("candidate_steps", []),
            "called_get_step_details": bool(tool_info.get("called_get_step_details")),
            "latency_ms": tool_info.get("latency_ms"),
            "result_size_bytes": tool_info.get("result_size_bytes"),
            "timestamp": timestamp,
        }
        final_tool_calls.append(record)
        round_state.judge_tool_timeline.append({"type": "tool_call", **record})
        _publish_event(
            event_bus,
            session_id,
            "judge_tool_call",
            {
                "type": "judge_tool_call",
                "session_id": session_id,
                "round": round_num,
                "phase": "final",
                **record,
                "tool_calls_count": len(final_tool_calls),
            },
        )

    judge_result = judge_client.call_with_tools(
        current_prompt=current_prompt,
        current_round=round_state,
        history_rounds=history_rounds,
        weights=weights,
        session_id=session_id,
        round_number=round_num,
        tools=None,
        tool_choice="auto",
        max_tool_iterations=getattr(judge_client, "max_tool_iterations", 10),
        max_retries=3,
        on_tool_call=on_final_tool_call,
        extra_context=extra_context,
        on_tool_intent=on_final_tool_intent,
    )

    round_state.judge_tool_calls = list(final_tool_calls)
    round_state.judge_final_tool_calls = list(final_tool_calls)

    decision_summary = (
        (judge_result.get("judge_debug", {}) or {}).get("tool_trace_summary")
        if isinstance(judge_result, dict)
        else {}
    ) or {}
    if final_tool_calls:
        summary = {
            "success_calls": sum(1 for call in final_tool_calls if not call.get("has_error")),
            "failed_calls": sum(1 for call in final_tool_calls if call.get("has_error")),
            "total_calls": len(final_tool_calls),
        }
        round_state.judge_tool_timeline.append(
            {
                "type": "tool_calls_complete",
                "phase": "final",
                "total_calls": len(final_tool_calls),
                "summary": summary,
                "decision_summary": decision_summary,
                "timestamp": datetime.now().isoformat(),
            }
        )
        _publish_event(
            event_bus,
            session_id,
            "judge_tool_calls_complete",
            {
                "type": "judge_tool_calls_complete",
                "session_id": session_id,
                "round": round_num,
                "phase": "final",
                "tool_calls": final_tool_calls,
                "total_calls": len(final_tool_calls),
                "summary": summary,
                "decision_summary": decision_summary,
            },
        )

    if judge_result.get("new_prompt"):
        logger.info(
            f"[{session_id}] Round {round_num + 1}: Got new prompt (length={len(judge_result['new_prompt'])})"
        )
        round_state.judge_analysis = judge_result.get("analysis", "")
        round_state.judge_suggested_prompt = judge_result["new_prompt"]
        round_state.judge_debug = (judge_result.get("judge_debug", {}) or {})
        _publish_event(
            event_bus,
            session_id,
            "judge_result",
            {
                "type": "judge_result",
                "session_id": session_id,
                "round": round_num,
                "phase": "final",
                "analysis": round_state.judge_analysis,
                "new_prompt": round_state.judge_suggested_prompt,
                "new_prompt_length": len(round_state.judge_suggested_prompt),
                "case_analyses_count": len(round_state.judge_case_analyses),
                "judge_debug_summary": round_state.judge_debug.get("tool_trace_summary"),
            },
        )
        update_tuning_state(session_id, session)
        return judge_result["new_prompt"]

    logger.warning(
        f"[{session_id}] Round {round_num + 1}: Judge final synthesis failed, keeping current prompt"
    )
    debug_info = judge_result.get("judge_debug", {}) or {}
    debug_ref = (
        f" [debug_ref={debug_info.get('failure_type')}]"
        if debug_info.get("failure_type")
        else ""
    )
    round_state.judge_debug = debug_info
    round_state.judge_analysis = (
        f"Judge LLM 失败: {judge_result.get('analysis', 'Unknown')}{debug_ref}"
    )
    round_state.judge_suggested_prompt = ""
    _publish_event(
        event_bus,
        session_id,
        "error",
        {
            "type": "error",
            "session_id": session_id,
            "round": round_num,
            "phase": "final",
            "message": "Judge LLM 失败，保持当前 prompt 继续下一轮",
        },
    )
    update_tuning_state(session_id, session)
    return current_prompt


def _run_backtests_sync(
    session: TuningSession,
    round_state: TuningRound,
    test_cases: list,
    system_prompt: str,
    backtest_profile: dict,
    config_dict: dict,
    orchestrator: "TuningOrchestrator",
    weights: ScoringWeights,
    max_rounds: int,
):
    """Run all backtests for a round synchronously."""
    total_cases = len(test_cases)
    session_id = session.session_id

    for idx, tc in enumerate(test_cases):
        if stop_requested(session_id):
            logger.info(
                f"[{session_id}] Stop requested at backtest {idx + 1}/{total_cases}"
            )
            break

        logger.info(
            f"[{session_id}] Backtest {idx + 1}/{total_cases}: "
            f"{tc['stock_code']} ({tc['start_date']} ~ {tc['end_date']})"
        )

        result = BacktestCaseResult(
            test_case=tc,
            status="running",
        )
        round_state.backtest_results.append(result)

        session.progress_detail = (
            f"第 {round_state.round_number + 1}/{max_rounds} 轮 - "
            f"回测 {idx + 1}/{total_cases}: {tc['stock_code']} "
            f"({tc['start_date']} ~ {tc['end_date']})"
        )
        _update_progress(session, max_rounds, test_cases)
        update_tuning_state(session_id, session)

        # Run backtest synchronously (this is the whole point — own GIL, no contention)
        backtest_result = orchestrator._run_single_backtest(tc, system_prompt)

        if backtest_result["success"]:
            result.status = "completed"
            result.metrics = backtest_result["metrics"]
            result.total_return = backtest_result["total_return"]
            result.buy_and_hold_return = backtest_result["buy_and_hold_return"]
            result.excess_return = result.total_return - result.buy_and_hold_return
            result.max_drawdown = backtest_result["max_drawdown"]
            result.composite_score = compute_composite_score(
                result.metrics,
                result.buy_and_hold_return,
                weights,
            )
            result.step_records = backtest_result.get("step_records", [])
            result.step_io_index = backtest_result.get("step_io_index", {})
            result.detailed_metrics = backtest_result.get("detailed_metrics", {})
            result.prompt_snapshot = backtest_result.get("prompt_snapshot", {})
            logger.info(
                f"[{session_id}] Backtest {idx + 1}/{total_cases} completed: "
                f"total_return={result.total_return:.2f}%, score={result.composite_score:.4f}"
            )
        else:
            result.status = "failed"
            result.error = backtest_result.get("error", "Unknown error")
            logger.error(
                f"[{session_id}] Backtest {idx + 1}/{total_cases} failed: {result.error}"
            )

        update_tuning_state(session_id, session)


def _get_judge_style_specs() -> List[Dict[str, str]]:
    """Fixed optimization style set for final judge."""
    return [
        {
            "style_id": "disruptive",
            "style_name": "颠覆优化",
            "instruction": (
                "以颠覆式改造为目标，允许重排章节与规则层级，重点修复系统性缺陷。"
                "除最终执行接口(action/reasoning JSON协议与action语义)外，可大幅重写交易逻辑。"
            ),
        },
        {
            "style_id": "conservative",
            "style_name": "小幅改动",
            "instruction": (
                "保持现有Prompt主体框架与章节顺序，只做必要的小幅修改，优先补洞而非重构。"
            ),
        },
        {
            "style_id": "threshold_only",
            "style_name": "阈值微调",
            "instruction": (
                "仅调整数值阈值、区间和触发条件，不新增大段新规则，不改动核心流程结构。"
            ),
        },
        {
            "style_id": "conflict_simplify",
            "style_name": "冲突简化",
            "instruction": (
                "优先识别并消解规则冲突/矛盾，减少重复规则，简化决策链路并保持可执行性。"
            ),
        },
    ]


def _baseline_metrics_from_round(round_state: TuningRound) -> Dict[str, float]:
    return {
        "avg_composite_score": float(round_state.avg_composite_score),
        "avg_excess_return": float(round_state.avg_excess_return),
        "avg_absolute_return": float(round_state.avg_absolute_return),
        "avg_max_drawdown": float(round_state.avg_max_drawdown),
    }


def _build_style_extra_context(base_context: str, spec: Dict[str, str]) -> str:
    seed_lines = ""
    if spec.get("seed_id"):
        seed_lines = (
            "\n## Seed Context\n"
            f"- seed_id: {spec.get('seed_id')}\n"
            f"- seed_name: {spec.get('seed_name')}\n"
            f"- seed_rank: {spec.get('seed_rank')}\n"
            f"- seed_prompt_hash: {spec.get('seed_prompt_hash')}"
        )
    style_block = (
        "## Final Judge 多策略优化模式\n"
        f"- candidate_id: {spec.get('candidate_id', '')}\n"
        f"- style_id: {spec['style_id']}\n"
        f"- style_name: {spec['style_name']}\n"
        f"- 优化要求: {spec['instruction']}\n"
        "- 硬约束: 最终执行接口必须保持不变，输出仍是 {action, reasoning} JSON 协议。\n"
        "- 交付要求: 输出完整可执行 new_prompt，不得包含修改标记。"
        f"{seed_lines}"
    )
    return f"{base_context}\n\n{style_block}" if base_context else style_block


def _build_seed_specs(
    session: TuningSession,
    current_prompt: str,
) -> List[Dict[str, Any]]:
    seeds: List[Dict[str, Any]] = []
    raw = session.carryover_seeds if isinstance(session.carryover_seeds, list) else []
    for item in raw:
        if not isinstance(item, dict):
            continue
        prompt = str(item.get("prompt", "") or "")
        if not prompt:
            continue
        seed_rank = item.get("seed_rank")
        try:
            seed_rank = int(seed_rank)
        except (TypeError, ValueError):
            seed_rank = 99
        seeds.append(
            {
                "seed_id": str(item.get("seed_id") or f"seed_{seed_rank}"),
                "seed_name": str(item.get("seed_name") or f"seed_{seed_rank}"),
                "seed_rank": seed_rank,
                "seed_prompt": prompt,
                "seed_prompt_hash": str(item.get("prompt_hash") or _hash_prompt(prompt)),
                "source_round": item.get("source_round"),
            }
        )
    seeds.sort(key=lambda row: int(row.get("seed_rank", 99)))
    if seeds:
        return seeds[:2]
    return [
        {
            "seed_id": "baseline",
            "seed_name": "baseline",
            "seed_rank": 1,
            "seed_prompt": str(current_prompt or ""),
            "seed_prompt_hash": _hash_prompt(current_prompt),
            "source_round": None,
        }
    ]


def _build_carryover_seed_bundle(
    row: Dict[str, Any],
    *,
    seed_rank: int,
    round_num: int,
) -> Dict[str, Any]:
    prompt = str(row.get("new_prompt") or "")
    return {
        "seed_id": f"round_{round_num + 1}_rank_{seed_rank}",
        "seed_name": "winner" if seed_rank == 1 else "runner_up",
        "seed_rank": seed_rank,
        "source_round": round_num,
        "style_id": row.get("style_id"),
        "style_name": row.get("style_name"),
        "candidate_id": row.get("candidate_id"),
        "prompt": prompt,
        "prompt_hash": _hash_prompt(prompt),
        "backtest_summary": row.get("backtest_summary"),
        "delta_vs_baseline": row.get("delta_vs_baseline"),
        "backtest_results": row.get("backtest_results") if isinstance(row.get("backtest_results"), list) else [],
    }


def _compute_delta_vs_baseline(
    summary: Dict[str, float], baseline: Dict[str, float]
) -> Dict[str, float]:
    return {
        "avg_composite_score": round(
            float(summary.get("avg_composite_score", 0.0))
            - float(baseline.get("avg_composite_score", 0.0)),
            6,
        ),
        "avg_excess_return": round(
            float(summary.get("avg_excess_return", 0.0))
            - float(baseline.get("avg_excess_return", 0.0)),
            4,
        ),
        "avg_absolute_return": round(
            float(summary.get("avg_absolute_return", 0.0))
            - float(baseline.get("avg_absolute_return", 0.0)),
            4,
        ),
        "avg_max_drawdown": round(
            float(summary.get("avg_max_drawdown", 0.0))
            - float(baseline.get("avg_max_drawdown", 0.0)),
            4,
        ),
    }


def _strategy_winner_key(row: Dict[str, Any]) -> tuple:
    summary = row.get("backtest_summary", {}) or {}
    return (
        float(summary.get("avg_composite_score", float("-inf"))),
        float(summary.get("avg_excess_return", float("-inf"))),
        float(summary.get("avg_absolute_return", float("-inf"))),
        float(summary.get("avg_max_drawdown", float("-inf"))),
    )


def _strategy_public_summary(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "candidate_id": row.get("candidate_id"),
        "seed_id": row.get("seed_id"),
        "seed_rank": row.get("seed_rank"),
        "seed_name": row.get("seed_name"),
        "seed_prompt_hash": row.get("seed_prompt_hash"),
        "style_id": row.get("style_id"),
        "style_name": row.get("style_name"),
        "status": row.get("status"),
        "failure_type": row.get("failure_type"),
        "backtest_summary": row.get("backtest_summary"),
        "delta_vs_baseline": row.get("delta_vs_baseline"),
    }


def _run_backtests_for_prompt_parallel(
    session_id: str,
    style_id: str,
    orchestrator: "TuningOrchestrator",
    test_cases: List[Dict[str, Any]],
    system_prompt: str,
    weights: ScoringWeights,
    case_parallelism: int,
) -> Dict[str, Any]:
    """Run one candidate prompt against all test cases in parallel."""
    total_cases = len(test_cases)
    if total_cases <= 0:
        return {
            "cancelled": False,
            "summary": {
                "avg_composite_score": 0.0,
                "avg_excess_return": 0.0,
                "avg_absolute_return": 0.0,
                "avg_max_drawdown": 0.0,
            },
            "completed_cases": 0,
            "failed_cases": 0,
            "results": [],
        }

    results: List[BacktestCaseResult] = [
        BacktestCaseResult(test_case=tc, status="pending") for tc in test_cases
    ]
    max_workers = max(1, min(case_parallelism, total_cases))
    cancelled = False
    futures_to_idx: Dict[Any, int] = {}
    executor = ThreadPoolExecutor(max_workers=max_workers)
    try:
        for idx, tc in enumerate(test_cases):
            if stop_requested(session_id):
                cancelled = True
                break
            results[idx].status = "running"
            future = executor.submit(orchestrator._run_single_backtest, tc, system_prompt)
            futures_to_idx[future] = idx

        if cancelled:
            return {
                "cancelled": True,
                "summary": {
                    "avg_composite_score": 0.0,
                    "avg_excess_return": 0.0,
                    "avg_absolute_return": 0.0,
                    "avg_max_drawdown": 0.0,
                },
                "completed_cases": 0,
                "failed_cases": total_cases,
                "results": _serialize_backtest_results(results, include_details=True),
            }

        for future in as_completed(list(futures_to_idx.keys())):
            idx = futures_to_idx[future]
            if stop_requested(session_id):
                cancelled = True
                break
            try:
                backtest_result = future.result()
            except Exception as exc:
                logger.error(
                    f"[{session_id}] Strategy {style_id} backtest future failed case={idx}: {exc}",
                    exc_info=True,
                )
                backtest_result = {
                    "success": False,
                    "error": f"Backtest execution exception: {exc}",
                }
            _apply_backtest_result(results[idx], backtest_result, weights)

        if cancelled:
            return {
                "cancelled": True,
                "summary": {
                    "avg_composite_score": 0.0,
                    "avg_excess_return": 0.0,
                    "avg_absolute_return": 0.0,
                    "avg_max_drawdown": 0.0,
                },
                "completed_cases": sum(1 for r in results if r.status == "completed"),
                "failed_cases": sum(1 for r in results if r.status == "failed"),
                "results": _serialize_backtest_results(results, include_details=True),
            }

        summary = compute_round_averages(results)
        completed_cases = sum(1 for r in results if r.status == "completed")
        failed_cases = sum(1 for r in results if r.status == "failed")
        return {
            "cancelled": False,
            "summary": summary,
            "completed_cases": completed_cases,
            "failed_cases": failed_cases,
            "results": _serialize_backtest_results(results, include_details=True),
        }
    finally:
        if cancelled:
            for pending in futures_to_idx:
                pending.cancel()
            executor.shutdown(wait=False, cancel_futures=True)
        else:
            executor.shutdown(wait=True)


def _run_final_judge_multi_strategy_sync(
    session: TuningSession,
    round_state: TuningRound,
    current_prompt: str,
    judge_client: JudgeLLMClient,
    weights: ScoringWeights,
    max_rounds: int,
    orchestrator: "TuningOrchestrator",
    test_cases: List[Dict[str, Any]],
    case_parallelism: int,
) -> str:
    """Run 4-style final judge + second-pass backtests, then pick the winner."""
    from streaming.event_bus import get_event_bus

    session_id = session.session_id
    round_num = round_state.round_number
    history_rounds = [r for r in session.rounds if r.round_number < round_num]
    event_bus = get_event_bus()
    strategy_specs = _get_judge_style_specs()
    seed_specs = _build_seed_specs(session=session, current_prompt=current_prompt)
    candidate_specs: List[Dict[str, Any]] = []
    for seed in seed_specs:
        for style in strategy_specs:
            row = dict(style)
            row.update(seed)
            row["candidate_id"] = f"{seed['seed_id']}::{style['style_id']}"
            candidate_specs.append(row)

    baseline = _baseline_metrics_from_round(round_state)
    round_state.judge_strategy_baseline = baseline
    round_state.judge_strategy_results = []
    round_state.judge_strategy_winner = {}
    round_state.judge_tool_calls = []
    round_state.judge_final_tool_calls = []

    session.progress_detail = f"第 {round_num + 1}/{max_rounds} 轮 - Judge多策略生成中..."
    session.updated_at = datetime.now().isoformat()
    update_tuning_state(session_id, session)

    _publish_event(
        event_bus,
        session_id,
        "judging_final",
        {
            "type": "judging_final",
            "session_id": session_id,
            "round": round_num,
            "phase": "final",
            "mode": "multi_strategy",
            "case_analyses_count": len(round_state.judge_case_analyses),
            "total_strategies": len(candidate_specs),
            "seed_count": len(seed_specs),
            "timestamp": datetime.now().isoformat(),
        },
    )
    _publish_event(
        event_bus,
        session_id,
        "judging",
        {
            "type": "judging",
            "session_id": session_id,
            "round": round_num,
            "phase": "final",
            "mode": "multi_strategy",
            "timestamp": datetime.now().isoformat(),
        },
    )

    base_context = _build_case_summary_context(round_state)

    def _run_single_strategy_judge(spec: Dict[str, Any]) -> Dict[str, Any]:
        style_id = spec["style_id"]
        style_name = spec["style_name"]
        seed_id = spec.get("seed_id")
        seed_name = spec.get("seed_name")
        seed_rank = spec.get("seed_rank")
        seed_prompt = str(spec.get("seed_prompt", "") or "")
        candidate_id = spec.get("candidate_id")
        if stop_requested(session_id):
            return {
                "candidate_id": candidate_id,
                "seed_id": seed_id,
                "seed_name": seed_name,
                "seed_rank": seed_rank,
                "seed_prompt_hash": spec.get("seed_prompt_hash"),
                "style_id": style_id,
                "style_name": style_name,
                "status": "failed",
                "failure_type": "cancelled",
                "analysis": "",
                "new_prompt": "",
                "new_prompt_length": 0,
                "judge_debug": {"failure_type": "cancelled"},
            }
        extra_context = _build_style_extra_context(base_context, spec)
        try:
            local_client = JudgeLLMClient(judge_client.config)
            judge_result = local_client.call_with_tools(
                current_prompt=seed_prompt,
                current_round=round_state,
                history_rounds=history_rounds,
                weights=weights,
                session_id=session_id,
                round_number=round_num,
                tools=None,
                tool_choice="auto",
                max_tool_iterations=getattr(local_client, "max_tool_iterations", 10),
                max_retries=3,
                on_tool_call=None,
                extra_context=extra_context,
                on_tool_intent=None,
            )
        except Exception as exc:
            logger.error(
                f"[{session_id}] Strategy judge failed style={style_id}: {exc}",
                exc_info=True,
            )
            return {
                "candidate_id": candidate_id,
                "seed_id": seed_id,
                "seed_name": seed_name,
                "seed_rank": seed_rank,
                "seed_prompt_hash": spec.get("seed_prompt_hash"),
                "style_id": style_id,
                "style_name": style_name,
                "status": "failed",
                "failure_type": "judge_api_error",
                "analysis": "",
                "new_prompt": "",
                "new_prompt_length": 0,
                "judge_debug": {"failure_type": "judge_api_error", "error": str(exc)},
            }

        new_prompt = str(judge_result.get("new_prompt", "") or "")
        debug_info = judge_result.get("judge_debug", {}) or {}
        if not new_prompt:
            return {
                "candidate_id": candidate_id,
                "seed_id": seed_id,
                "seed_name": seed_name,
                "seed_rank": seed_rank,
                "seed_prompt_hash": spec.get("seed_prompt_hash"),
                "style_id": style_id,
                "style_name": style_name,
                "status": "failed",
                "failure_type": str(debug_info.get("failure_type") or "judge_empty_prompt"),
                "analysis": str(judge_result.get("analysis", "") or ""),
                "new_prompt": "",
                "new_prompt_length": 0,
                "judge_debug": debug_info,
            }

        return {
            "candidate_id": candidate_id,
            "seed_id": seed_id,
            "seed_name": seed_name,
            "seed_rank": seed_rank,
            "seed_prompt_hash": spec.get("seed_prompt_hash"),
            "style_id": style_id,
            "style_name": style_name,
            "status": "judge_completed",
            "failure_type": None,
            "analysis": str(judge_result.get("analysis", "") or ""),
            "new_prompt": new_prompt,
            "new_prompt_length": len(new_prompt),
            "judge_debug": debug_info,
        }

    judge_results_by_candidate: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(8, len(candidate_specs)))) as pool:
        futures = {
            pool.submit(_run_single_strategy_judge, spec): spec["candidate_id"]
            for spec in candidate_specs
        }
        for future in as_completed(list(futures.keys())):
            candidate_id = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                logger.error(
                    f"[{session_id}] Strategy judge future failed candidate={candidate_id}: {exc}",
                    exc_info=True,
                )
                spec = next(s for s in candidate_specs if s["candidate_id"] == candidate_id)
                result = {
                    "candidate_id": candidate_id,
                    "seed_id": spec.get("seed_id"),
                    "seed_name": spec.get("seed_name"),
                    "seed_rank": spec.get("seed_rank"),
                    "seed_prompt_hash": spec.get("seed_prompt_hash"),
                    "style_id": spec["style_id"],
                    "style_name": spec["style_name"],
                    "status": "failed",
                    "failure_type": "judge_future_exception",
                    "analysis": "",
                    "new_prompt": "",
                    "new_prompt_length": 0,
                    "judge_debug": {"failure_type": "judge_future_exception", "error": str(exc)},
                }
            judge_results_by_candidate[candidate_id] = result

    if stop_requested(session_id):
        session.status = "cancelled"
        session.cancel_requested = True
        session.progress_detail = "调优已取消"
        session.updated_at = datetime.now().isoformat()
        update_tuning_state(session_id, session)
        return current_prompt

    session.progress_detail = f"第 {round_num + 1}/{max_rounds} 轮 - 多策略二次回测中..."
    session.updated_at = datetime.now().isoformat()
    update_tuning_state(session_id, session)

    def _run_single_strategy_backtest(item: Dict[str, Any]) -> Dict[str, Any]:
        row = dict(item)
        if row.get("status") != "judge_completed" or not row.get("new_prompt"):
            row["status"] = "failed"
            if not row.get("failure_type"):
                row["failure_type"] = "judge_empty_prompt"
            row["backtest_summary"] = None
            row["delta_vs_baseline"] = None
            row["backtest_results"] = []
            return row

        report = _run_backtests_for_prompt_parallel(
            session_id=session_id,
            style_id=str(row.get("candidate_id") or row.get("style_id")),
            orchestrator=orchestrator,
            test_cases=test_cases,
            system_prompt=row["new_prompt"],
            weights=weights,
            case_parallelism=case_parallelism,
        )
        if report.get("cancelled"):
            row["status"] = "failed"
            row["failure_type"] = "cancelled"
            row["backtest_summary"] = None
            row["delta_vs_baseline"] = None
            row["backtest_results"] = report.get("results", []) or []
            return row

        completed_cases = int(report.get("completed_cases", 0))
        summary = report.get("summary", {}) or {}
        if completed_cases <= 0:
            row["status"] = "failed"
            row["failure_type"] = "strategy_backtest_all_failed"
            row["backtest_summary"] = summary
            row["delta_vs_baseline"] = None
            row["backtest_results"] = report.get("results", []) or []
            return row

        row["status"] = "completed"
        row["failure_type"] = None
        row["backtest_summary"] = summary
        row["delta_vs_baseline"] = _compute_delta_vs_baseline(summary, baseline)
        row["backtest_results"] = report.get("results", []) or []
        return row

    backtested_by_candidate: Dict[str, Dict[str, Any]] = {}
    candidate_rows = list(judge_results_by_candidate.values())
    with ThreadPoolExecutor(max_workers=max(1, min(8, len(candidate_rows)))) as pool:
        futures = {
            pool.submit(_run_single_strategy_backtest, row): row["candidate_id"]
            for row in candidate_rows
        }
        for future in as_completed(list(futures.keys())):
            candidate_id = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                logger.error(
                    f"[{session_id}] Strategy backtest future failed candidate={candidate_id}: {exc}",
                    exc_info=True,
                )
                spec = next(s for s in candidate_specs if s["candidate_id"] == candidate_id)
                row = {
                    "candidate_id": candidate_id,
                    "seed_id": spec.get("seed_id"),
                    "seed_name": spec.get("seed_name"),
                    "seed_rank": spec.get("seed_rank"),
                    "seed_prompt_hash": spec.get("seed_prompt_hash"),
                    "style_id": spec["style_id"],
                    "style_name": spec["style_name"],
                    "status": "failed",
                    "failure_type": "strategy_backtest_exception",
                    "analysis": "",
                    "new_prompt": "",
                    "new_prompt_length": 0,
                    "judge_debug": {"failure_type": "strategy_backtest_exception", "error": str(exc)},
                    "backtest_summary": None,
                    "delta_vs_baseline": None,
                    "backtest_results": [],
                }
            backtested_by_candidate[candidate_id] = row
            _publish_event(
                event_bus,
                session_id,
                "judging_strategy_result",
                {
                    "type": "judging_strategy_result",
                    "session_id": session_id,
                    "round": round_num,
                    "phase": "final",
                    **_strategy_public_summary(row),
                    "timestamp": datetime.now().isoformat(),
                },
            )

    # Continue in next block: winner selection + persistence/events.
    ordered_results: List[Dict[str, Any]] = []
    for spec in candidate_specs:
        candidate_id = spec["candidate_id"]
        ordered_results.append(backtested_by_candidate.get(candidate_id) or {
            "candidate_id": candidate_id,
            "seed_id": spec.get("seed_id"),
            "seed_name": spec.get("seed_name"),
            "seed_rank": spec.get("seed_rank"),
            "seed_prompt_hash": spec.get("seed_prompt_hash"),
            "style_id": spec["style_id"],
            "style_name": spec["style_name"],
            "status": "failed",
            "failure_type": "strategy_missing_result",
            "analysis": "",
            "new_prompt": "",
            "new_prompt_length": 0,
            "judge_debug": {"failure_type": "strategy_missing_result"},
            "backtest_summary": None,
            "delta_vs_baseline": None,
            "backtest_results": [],
        })

    return _finalize_multi_strategy_result(
        session=session,
        round_state=round_state,
        current_prompt=current_prompt,
        ordered_results=ordered_results,
        baseline=baseline,
        event_bus=event_bus,
    )


def _finalize_multi_strategy_result(
    session: TuningSession,
    round_state: TuningRound,
    current_prompt: str,
    ordered_results: List[Dict[str, Any]],
    baseline: Dict[str, float],
    event_bus,
) -> str:
    """Persist/publish multi-strategy results and return selected prompt."""
    session_id = session.session_id
    round_num = round_state.round_number
    baseline_score = float(baseline.get("avg_composite_score", float("-inf")))

    # Keep persistent state compact: strip full prompts and per-case details.
    persisted_results: List[Dict[str, Any]] = []
    for row in ordered_results:
        safe_row = dict(row)
        safe_row.pop("new_prompt", None)
        safe_row.pop("backtest_results", None)
        persisted_results.append(safe_row)

    round_state.candidate_pool_size = len(ordered_results)
    round_state.judge_strategy_baseline = dict(baseline)
    round_state.judge_strategy_results = persisted_results

    strategy_public_rows = [_strategy_public_summary(row) for row in ordered_results]
    completed_rows = [
        row
        for row in ordered_results
        if row.get("status") == "completed" and isinstance(row.get("backtest_summary"), dict)
    ]
    sorted_rows = sorted(completed_rows, key=_strategy_winner_key, reverse=True)
    winner_row = sorted_rows[0] if sorted_rows else None
    runner_up_row = sorted_rows[1] if len(sorted_rows) > 1 else None
    round_state.judge_strategy_top2 = [
        _strategy_public_summary(item)
        for item in [winner_row, runner_up_row]
        if isinstance(item, dict)
    ]

    if winner_row and str(winner_row.get("new_prompt", "")).strip():
        winner_prompt = str(winner_row.get("new_prompt") or "")
        winner_summary = winner_row.get("backtest_summary", {}) or {}
        winner_delta = winner_row.get("delta_vs_baseline", {}) or {}
        winner_score = float(winner_summary.get("avg_composite_score", float("-inf")))
        improved = winner_score > baseline_score
        winner_public = _strategy_public_summary(winner_row)
        winner_public["new_prompt_length"] = len(winner_prompt)
        winner_public["improved_over_baseline"] = improved
        round_state.judge_strategy_winner = winner_public
        if improved:
            session.no_improve_streak = 0
            session.early_stop_reason = ""
            carryover: List[Dict[str, Any]] = [
                _build_carryover_seed_bundle(
                    winner_row,
                    seed_rank=1,
                    round_num=round_num,
                )
            ]
            if runner_up_row and str(runner_up_row.get("new_prompt", "")).strip():
                carryover.append(
                    _build_carryover_seed_bundle(
                        runner_up_row,
                        seed_rank=2,
                        round_num=round_num,
                    )
                )
            session.carryover_seeds = carryover
            round_state.judge_suggested_prompt = winner_prompt
            round_state.judge_analysis = (
                "Judge 多策略优化完成并超过基线，已选择最优策略："
                f"{winner_row.get('style_name')}({winner_row.get('style_id')})；"
                f"avg_score={winner_score:.4f}，"
                f"较基线变化={float(winner_delta.get('avg_composite_score', 0.0)):+.4f}。"
            )
            round_state.judge_debug = {
                "mode": "multi_strategy",
                "strategy_count": len(ordered_results),
                "completed_count": len(completed_rows),
                "winner_style_id": winner_row.get("style_id"),
                "winner_metrics": winner_summary,
                "baseline": baseline,
                "improved_over_baseline": True,
                "carryover_seed_count": len(carryover),
            }

            _publish_event(
                event_bus,
                session_id,
                "judge_strategy_summary",
                {
                    "type": "judge_strategy_summary",
                    "session_id": session_id,
                    "round": round_num,
                    "phase": "final",
                    "mode": "multi_strategy",
                    "baseline": baseline,
                    "strategies": strategy_public_rows,
                    "winner": winner_public,
                    "improved_over_baseline": True,
                    "carryover_seed_count": len(carryover),
                    "timestamp": datetime.now().isoformat(),
                },
            )
            _publish_event(
                event_bus,
                session_id,
                "judge_result",
                {
                    "type": "judge_result",
                    "session_id": session_id,
                    "round": round_num,
                    "phase": "final",
                    "mode": "multi_strategy",
                    "analysis": round_state.judge_analysis,
                    "new_prompt": winner_prompt,
                    "new_prompt_length": len(winner_prompt),
                    "baseline": baseline,
                    "strategies": strategy_public_rows,
                    "winner": winner_public,
                    "improved_over_baseline": True,
                },
            )
            update_tuning_state(session_id, session)
            return winner_prompt

        session.no_improve_streak = int(session.no_improve_streak) + 1
        session.carryover_seeds = []
        round_state.judge_suggested_prompt = ""
        round_state.judge_analysis = (
            "Judge 多策略优化已完成，但最优候选未超过本轮基线Prompt；"
            "保持当前Prompt不变并继续迭代。"
            f"(连续未提升: {session.no_improve_streak})"
        )
        round_state.judge_debug = {
            "failure_type": "multi_strategy_not_improved",
            "mode": "multi_strategy",
            "strategy_count": len(ordered_results),
            "completed_count": len(completed_rows),
            "winner_style_id": winner_row.get("style_id"),
            "winner_metrics": winner_summary,
            "baseline": baseline,
            "improved_over_baseline": False,
            "no_improve_streak": session.no_improve_streak,
        }

        _publish_event(
            event_bus,
            session_id,
            "judge_strategy_summary",
            {
                "type": "judge_strategy_summary",
                "session_id": session_id,
                "round": round_num,
                "phase": "final",
                "mode": "multi_strategy",
                "baseline": baseline,
                "strategies": strategy_public_rows,
                "winner": winner_public,
                "improved_over_baseline": False,
                "no_improve_streak": session.no_improve_streak,
                "timestamp": datetime.now().isoformat(),
            },
        )
        _publish_event(
            event_bus,
            session_id,
            "judge_result",
            {
                "type": "judge_result",
                "session_id": session_id,
                "round": round_num,
                "phase": "final",
                "mode": "multi_strategy",
                "analysis": round_state.judge_analysis,
                "new_prompt": "",
                "new_prompt_length": 0,
                "baseline": baseline,
                "strategies": strategy_public_rows,
                "winner": winner_public,
                "improved_over_baseline": False,
                "no_improve_streak": session.no_improve_streak,
            },
        )
        update_tuning_state(session_id, session)
        return current_prompt

    round_state.judge_strategy_winner = {}
    round_state.judge_suggested_prompt = ""
    session.no_improve_streak = int(session.no_improve_streak) + 1
    session.carryover_seeds = []
    round_state.judge_analysis = (
        "Judge 多策略优化失败：所有策略均未产出可用候选Prompt，保持当前Prompt不变。"
        f"(连续未提升: {session.no_improve_streak})"
    )
    round_state.judge_debug = {
        "failure_type": "multi_strategy_all_failed",
        "mode": "multi_strategy",
        "strategy_count": len(ordered_results),
        "baseline": baseline,
        "no_improve_streak": session.no_improve_streak,
        "strategies": [
            {
                "style_id": row.get("style_id"),
                "status": row.get("status"),
                "failure_type": row.get("failure_type"),
            }
            for row in ordered_results
        ],
    }

    _publish_event(
        event_bus,
        session_id,
        "judge_strategy_summary",
        {
            "type": "judge_strategy_summary",
            "session_id": session_id,
            "round": round_num,
            "phase": "final",
            "mode": "multi_strategy",
            "baseline": baseline,
            "strategies": strategy_public_rows,
            "winner": None,
            "no_improve_streak": session.no_improve_streak,
            "timestamp": datetime.now().isoformat(),
        },
    )
    _publish_event(
        event_bus,
        session_id,
        "error",
        {
            "type": "error",
            "session_id": session_id,
            "round": round_num,
            "phase": "final",
            "message": "Judge 多策略优化失败，保持当前 prompt 继续下一轮",
            "failure_type": "multi_strategy_all_failed",
            "strategies": strategy_public_rows,
            "no_improve_streak": session.no_improve_streak,
            "timestamp": datetime.now().isoformat(),
        },
    )
    update_tuning_state(session_id, session)
    return current_prompt


def _publish_event(event_bus, session_id: str, event_type: str, payload: Dict[str, Any]):
    """Publish event and swallow cross-process/event-bus errors."""
    try:
        event_bus.publish(session_id, event_type, payload)
    except Exception as exc:
        logger.debug(
            f"[{session_id}] Failed to publish event={event_type}: {exc}"
        )

    if not _PUSH_OUTPUT_URL or event_type not in _BRIDGED_EVENT_TYPES:
        return

    body = {
        "session_id": session_id,
        "event_type": event_type,
        "data": payload if isinstance(payload, dict) else {"value": payload},
    }
    try:
        req = urllib.request.Request(
            _PUSH_OUTPUT_URL,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2.0):
            pass
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        logger.debug(
            f"[{session_id}] push-output bridge failed event={event_type}: {exc}"
        )


def _summarize_tool_result(result: Any) -> str:
    """Create compact tool result summary for timeline/UI display."""
    if result is None:
        return "-"
    if isinstance(result, str):
        text = result
    elif isinstance(result, (int, float, bool)):
        text = str(result)
    else:
        try:
            text = json.dumps(result, ensure_ascii=False, default=str)
        except Exception:
            text = str(result)
    text = text.strip()
    if len(text) > 280:
        return text[:280] + "..."
    return text or "-"


def _resolve_case_failure_type(case_judge_result: Any) -> Optional[str]:
    """Resolve whether case-analysis is truly failed and return failure_type."""
    if not isinstance(case_judge_result, dict):
        return "case_analysis_invalid_result"

    case_debug = case_judge_result.get("judge_debug", {})
    if isinstance(case_debug, dict):
        failure_type = str(case_debug.get("failure_type", "")).strip()
        if failure_type:
            return failure_type

    analysis_text = str(case_judge_result.get("analysis", "") or "").strip()
    case_summary = case_judge_result.get("case_summary", {})
    has_structured_summary = (
        isinstance(case_summary, dict)
        and (
            bool(case_summary.get("stock_code"))
            or bool(case_summary.get("case_label"))
            or bool(case_summary.get("main_defects"))
            or bool(case_summary.get("root_causes"))
            or bool(case_summary.get("fix_directions"))
            or bool(case_summary.get("evidence"))
        )
    )
    if not analysis_text and not has_structured_summary:
        return "case_analysis_empty_result"
    return None


def _build_case_summary_context(round_state: TuningRound) -> str:
    """Build final-synthesis context from per-case summaries and full analyses."""
    context, _ = build_final_judge_case_context(round_state.judge_case_analyses)
    return context


def _run_judge_phase_sync(
    session: TuningSession,
    round_state: TuningRound,
    current_prompt: str,
    judge_client: JudgeLLMClient,
    weights: ScoringWeights,
    max_rounds: int,
) -> str:
    """Run case-by-case judge analysis first, then run final synthesis."""
    from streaming.event_bus import get_event_bus

    session_id = session.session_id
    round_num = round_state.round_number
    history_rounds = [r for r in session.rounds if r.round_number < round_num]
    event_bus = get_event_bus()
    phase_ts = datetime.now().isoformat()

    logger.info(
        f"[{session_id}] Round {round_num + 1}: Running per-case Judge analysis + final synthesis..."
    )
    round_state.status = "judging"
    round_state.judge_case_analyses = []
    round_state.judge_tool_calls = []
    round_state.judge_final_tool_calls = []
    round_state.judge_strategy_baseline = {}
    round_state.judge_strategy_results = []
    round_state.judge_strategy_winner = {}
    round_state.judge_debug = {}
    if not isinstance(round_state.judge_tool_timeline, list):
        round_state.judge_tool_timeline = []

    session.progress_detail = f"第 {round_num + 1}/{max_rounds} 轮 - Judge分案分析中..."
    session.updated_at = phase_ts
    update_tuning_state(session_id, session)

    _publish_event(
        event_bus,
        session_id,
        "judging",
        {
            "type": "judging",
            "session_id": session_id,
            "round": round_num,
            "phase": "case",
            "total_cases": len(round_state.backtest_results),
            "timestamp": phase_ts,
        },
    )

    failed_cases: List[Dict[str, Any]] = []

    for case_index, case_result in enumerate(round_state.backtest_results):
        if stop_requested(session_id):
            session.status = "cancelled"
            session.cancel_requested = True
            session.progress_detail = "调优已取消"
            update_tuning_state(session_id, session)
            return current_prompt

        stock_code = str(case_result.test_case.get("stock_code", "")).strip()
        case_label = str(case_result.test_case.get("label", "")).strip()
        started_at = datetime.now().isoformat()
        session.progress_detail = (
            f"第 {round_num + 1}/{max_rounds} 轮 - Judge分案分析 "
            f"{case_index + 1}/{len(round_state.backtest_results)}"
            f"{f' ({stock_code})' if stock_code else ''}"
        )
        session.updated_at = started_at
        update_tuning_state(session_id, session)

        _publish_event(
            event_bus,
            session_id,
            "judging_case_start",
            {
                "type": "judging_case_start",
                "session_id": session_id,
                "round": round_num,
                "phase": "case",
                "case_index": case_index,
                "total_cases": len(round_state.backtest_results),
                "stock_code": stock_code,
                "label": case_label,
                "timestamp": started_at,
            },
        )

        case_tool_calls: List[Dict[str, Any]] = []

        def on_case_tool_intent(intent_info):
            timestamp = intent_info.get("timestamp") or datetime.now().isoformat()
            planned_tools = intent_info.get("planned_tools") or []
            timeline_entry = {
                "type": "intent",
                "phase": "case",
                "case_index": case_index,
                "stock_code": stock_code,
                "iteration": intent_info.get("iteration"),
                "assistant_pre_tool_text": intent_info.get("assistant_pre_tool_text", ""),
                "planned_tools": planned_tools,
                "planned_tool_names": [
                    row.get("tool") for row in planned_tools if isinstance(row, dict)
                ],
                "timestamp": timestamp,
            }
            round_state.judge_tool_timeline.append(timeline_entry)
            _publish_event(
                event_bus,
                session_id,
                "judge_tool_intent",
                {
                    "type": "judge_tool_intent",
                    "session_id": session_id,
                    "round": round_num,
                    "phase": "case",
                    "case_index": case_index,
                    "stock_code": stock_code,
                    "iteration": intent_info.get("iteration"),
                    "assistant_pre_tool_text": intent_info.get("assistant_pre_tool_text", ""),
                    "planned_tools": planned_tools,
                    "timestamp": timestamp,
                },
            )

        def on_case_tool_call(tool_info):
            timestamp = datetime.now().isoformat()
            record = {
                "tool": tool_info.get("tool"),
                "arguments": tool_info.get("arguments"),
                "result_summary": _summarize_tool_result(tool_info.get("result")),
                "has_error": bool(tool_info.get("error")),
                "error": tool_info.get("error"),
                "phase": "case",
                "case_index": case_index,
                "stock_code": stock_code,
                "iteration": tool_info.get("iteration"),
                "tool_call_id": tool_info.get("tool_call_id"),
                "assistant_pre_tool_text": tool_info.get("assistant_pre_tool_text", ""),
                "candidate_steps": tool_info.get("candidate_steps", []),
                "called_get_step_details": bool(tool_info.get("called_get_step_details")),
                "latency_ms": tool_info.get("latency_ms"),
                "result_size_bytes": tool_info.get("result_size_bytes"),
                "timestamp": timestamp,
            }
            case_tool_calls.append(record)
            round_state.judge_tool_timeline.append(
                {
                    "type": "tool_call",
                    **record,
                }
            )
            _publish_event(
                event_bus,
                session_id,
                "judge_tool_call",
                {
                    "type": "judge_tool_call",
                    "session_id": session_id,
                    "round": round_num,
                    "phase": "case",
                    "case_index": case_index,
                    "stock_code": stock_code,
                    **record,
                    "tool_calls_count": len(case_tool_calls),
                },
            )

        case_judge_result = judge_client.call_case_analysis_with_tools(
            current_prompt=current_prompt,
            current_round=round_state,
            case_result=case_result.to_dict(include_details=False),
            weights=weights,
            session_id=session_id,
            round_number=round_num,
            case_index=case_index,
            tools=None,
            tool_choice="auto",
            max_tool_iterations=judge_client.max_tool_iterations,
            max_retries=3,
            on_tool_call=on_case_tool_call,
            on_tool_intent=on_case_tool_intent,
        )

        failure_type = _resolve_case_failure_type(case_judge_result)
        case_failed = bool(failure_type)
        case_debug = case_judge_result.get("judge_debug", {}) or {}
        if case_failed and isinstance(case_debug, dict) and not case_debug.get("failure_type"):
            case_debug = dict(case_debug)
            case_debug["failure_type"] = failure_type
        success_calls = sum(1 for call in case_tool_calls if not call.get("has_error"))
        failed_calls = len(case_tool_calls) - success_calls
        case_entry = {
            "case_index": case_index,
            "stock_code": stock_code,
            "case_label": case_label,
            "status": "failed" if case_failed else "completed",
            "failure_type": failure_type,
            "analysis": case_judge_result.get("analysis", ""),
            "case_summary": case_judge_result.get("case_summary", {}),
            "judge_tool_calls": case_tool_calls,
            "judge_tool_calls_count": len(case_tool_calls),
            "judge_tool_calls_summary": {
                "success_calls": success_calls,
                "failed_calls": failed_calls,
                "total_calls": len(case_tool_calls),
            },
            "judge_debug": case_debug,
            "timestamp": datetime.now().isoformat(),
        }
        round_state.judge_case_analyses.append(case_entry)

        decision_summary = case_debug.get("tool_trace_summary", {}) if isinstance(case_debug, dict) else {}
        if case_tool_calls:
            round_state.judge_tool_timeline.append(
                {
                    "type": "tool_calls_complete",
                    "phase": "case",
                    "case_index": case_index,
                    "stock_code": stock_code,
                    "total_calls": len(case_tool_calls),
                    "summary": case_entry["judge_tool_calls_summary"],
                    "decision_summary": decision_summary,
                    "timestamp": datetime.now().isoformat(),
                }
            )
            _publish_event(
                event_bus,
                session_id,
                "judge_tool_calls_complete",
                {
                    "type": "judge_tool_calls_complete",
                    "session_id": session_id,
                    "round": round_num,
                    "phase": "case",
                    "case_index": case_index,
                    "stock_code": stock_code,
                    "tool_calls": case_tool_calls,
                    "total_calls": len(case_tool_calls),
                    "summary": case_entry["judge_tool_calls_summary"],
                    "decision_summary": decision_summary,
                },
            )

        _publish_event(
            event_bus,
            session_id,
            "judging_case_result",
            {
                "type": "judging_case_result",
                "session_id": session_id,
                "round": round_num,
                "phase": "case",
                "case_index": case_index,
                "total_cases": len(round_state.backtest_results),
                "stock_code": stock_code,
                "label": case_label,
                "status": case_entry["status"],
                "analysis": case_entry["analysis"],
                "case_summary": case_entry["case_summary"],
                "has_error": case_failed,
                "error": failure_type if case_failed else None,
                "timestamp": datetime.now().isoformat(),
            },
        )

        if case_failed:
            failed_cases.append(
                {
                    "case_index": case_index,
                    "stock_code": stock_code,
                    "failure_type": failure_type or "case_analysis_unknown_failure",
                }
            )

        update_tuning_state(session_id, session)

    if failed_cases:
        fail_text = "；".join(
            f"case#{item['case_index'] + 1}({item['stock_code']})={item['failure_type']}"
            for item in failed_cases
        )
        round_state.judge_analysis = (
            "Judge 分案分析失败，已阻断本轮总评与Prompt更新。"
            f"失败用例: {fail_text}"
        )
        round_state.judge_suggested_prompt = ""
        round_state.judge_debug = {
            "failure_type": "case_analysis_blocked",
            "failed_cases": failed_cases,
            "timestamp": datetime.now().isoformat(),
        }
        logger.warning(
            f"[{session_id}] Round {round_num + 1}: blocked final synthesis due to failed case analyses: {fail_text}"
        )
        _publish_event(
            event_bus,
            session_id,
            "error",
            {
                "type": "error",
                "session_id": session_id,
                "round": round_num,
                "message": "分案分析存在失败，已阻断本轮总评和Prompt更新",
                "failed_cases": failed_cases,
                "phase": "case",
                "timestamp": datetime.now().isoformat(),
            },
        )
        return current_prompt

    session.progress_detail = f"第 {round_num + 1}/{max_rounds} 轮 - Judge汇总分析中..."
    session.updated_at = datetime.now().isoformat()
    update_tuning_state(session_id, session)

    _publish_event(
        event_bus,
        session_id,
        "judging_final",
        {
            "type": "judging_final",
            "session_id": session_id,
            "round": round_num,
            "phase": "final",
            "case_analyses_count": len(round_state.judge_case_analyses),
            "timestamp": datetime.now().isoformat(),
        },
    )
    _publish_event(
        event_bus,
        session_id,
        "judging",
        {
            "type": "judging",
            "session_id": session_id,
            "round": round_num,
            "phase": "final",
            "timestamp": datetime.now().isoformat(),
        },
    )

    final_tool_calls: List[Dict[str, Any]] = []
    extra_context = _build_case_summary_context(round_state)

    def on_final_tool_intent(intent_info):
        timestamp = intent_info.get("timestamp") or datetime.now().isoformat()
        planned_tools = intent_info.get("planned_tools") or []
        round_state.judge_tool_timeline.append(
            {
                "type": "intent",
                "phase": "final",
                "iteration": intent_info.get("iteration"),
                "assistant_pre_tool_text": intent_info.get("assistant_pre_tool_text", ""),
                "planned_tools": planned_tools,
                "planned_tool_names": [
                    row.get("tool") for row in planned_tools if isinstance(row, dict)
                ],
                "timestamp": timestamp,
            }
        )
        _publish_event(
            event_bus,
            session_id,
            "judge_tool_intent",
            {
                "type": "judge_tool_intent",
                "session_id": session_id,
                "round": round_num,
                "phase": "final",
                "iteration": intent_info.get("iteration"),
                "assistant_pre_tool_text": intent_info.get("assistant_pre_tool_text", ""),
                "planned_tools": planned_tools,
                "timestamp": timestamp,
            },
        )

    def on_final_tool_call(tool_info):
        timestamp = datetime.now().isoformat()
        record = {
            "tool": tool_info.get("tool"),
            "arguments": tool_info.get("arguments"),
            "result_summary": _summarize_tool_result(tool_info.get("result")),
            "has_error": bool(tool_info.get("error")),
            "error": tool_info.get("error"),
            "phase": "final",
            "iteration": tool_info.get("iteration"),
            "tool_call_id": tool_info.get("tool_call_id"),
            "assistant_pre_tool_text": tool_info.get("assistant_pre_tool_text", ""),
            "candidate_steps": tool_info.get("candidate_steps", []),
            "called_get_step_details": bool(tool_info.get("called_get_step_details")),
            "latency_ms": tool_info.get("latency_ms"),
            "result_size_bytes": tool_info.get("result_size_bytes"),
            "timestamp": timestamp,
        }
        final_tool_calls.append(record)
        round_state.judge_tool_timeline.append({"type": "tool_call", **record})
        _publish_event(
            event_bus,
            session_id,
            "judge_tool_call",
            {
                "type": "judge_tool_call",
                "session_id": session_id,
                "round": round_num,
                "phase": "final",
                **record,
                "tool_calls_count": len(final_tool_calls),
            },
        )

    judge_result = judge_client.call_with_tools(
        current_prompt=current_prompt,
        current_round=round_state,
        history_rounds=history_rounds,
        weights=weights,
        session_id=session_id,
        round_number=round_num,
        tools=None,
        tool_choice="auto",
        max_tool_iterations=judge_client.max_tool_iterations,
        max_retries=3,
        on_tool_call=on_final_tool_call,
        extra_context=extra_context,
        on_tool_intent=on_final_tool_intent,
    )

    round_state.judge_tool_calls = list(final_tool_calls)
    round_state.judge_final_tool_calls = list(final_tool_calls)

    decision_summary = (
        (judge_result.get("judge_debug", {}) or {}).get("tool_trace_summary")
        if isinstance(judge_result, dict)
        else {}
    ) or {}
    if final_tool_calls:
        summary = {
            "success_calls": sum(1 for call in final_tool_calls if not call.get("has_error")),
            "failed_calls": sum(1 for call in final_tool_calls if call.get("has_error")),
            "total_calls": len(final_tool_calls),
        }
        round_state.judge_tool_timeline.append(
            {
                "type": "tool_calls_complete",
                "phase": "final",
                "total_calls": len(final_tool_calls),
                "summary": summary,
                "decision_summary": decision_summary,
                "timestamp": datetime.now().isoformat(),
            }
        )
        _publish_event(
            event_bus,
            session_id,
            "judge_tool_calls_complete",
            {
                "type": "judge_tool_calls_complete",
                "session_id": session_id,
                "round": round_num,
                "phase": "final",
                "tool_calls": final_tool_calls,
                "total_calls": len(final_tool_calls),
                "summary": summary,
                "decision_summary": decision_summary,
            },
        )

    if judge_result.get("new_prompt"):
        logger.info(
            f"[{session_id}] Round {round_num + 1}: Got new prompt (length={len(judge_result['new_prompt'])})"
        )
        round_state.judge_analysis = judge_result.get("analysis", "")
        round_state.judge_suggested_prompt = judge_result["new_prompt"]
        round_state.judge_debug = (judge_result.get("judge_debug", {}) or {})
        _publish_event(
            event_bus,
            session_id,
            "judge_result",
            {
                "type": "judge_result",
                "session_id": session_id,
                "round": round_num,
                "phase": "final",
                "analysis": round_state.judge_analysis,
                "new_prompt": round_state.judge_suggested_prompt,
                "new_prompt_length": len(round_state.judge_suggested_prompt),
                "case_analyses_count": len(round_state.judge_case_analyses),
                "judge_debug_summary": round_state.judge_debug.get("tool_trace_summary"),
            },
        )
        return judge_result["new_prompt"]

    logger.warning(
        f"[{session_id}] Round {round_num + 1}: Judge final synthesis failed, keeping current prompt"
    )
    debug_info = judge_result.get("judge_debug", {}) or {}
    debug_ref = (
        f" [debug_ref={debug_info.get('failure_type')}]"
        if debug_info.get("failure_type")
        else ""
    )
    round_state.judge_debug = debug_info
    round_state.judge_analysis = (
        f"Judge LLM 失败: {judge_result.get('analysis', 'Unknown')}{debug_ref}"
    )
    round_state.judge_suggested_prompt = ""
    _publish_event(
        event_bus,
        session_id,
        "error",
        {
            "type": "error",
            "session_id": session_id,
            "round": round_num,
            "phase": "final",
            "message": "Judge LLM 失败，保持当前 prompt 继续下一轮",
        },
    )
    return current_prompt


def _update_progress(session: TuningSession, max_rounds: int, test_cases: list):
    """Update overall progress percentage."""
    total_backtests = max_rounds * len(test_cases)
    completed_backtests = 0
    for round_state in session.rounds:
        for row in round_state.backtest_results:
            if isinstance(row, dict):
                status = str(row.get("status", "")).strip().lower()
            else:
                status = str(getattr(row, "status", "")).strip().lower()
            if status in {"completed", "failed"}:
                completed_backtests += 1
    judge_work = max(0, session.current_round) * 0.5
    total_work = total_backtests + (max_rounds - 1) * 0.5
    if total_work > 0:
        session.overall_progress_percent = min(
            100.0, round((completed_backtests + judge_work) / total_work * 100, 1)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run prompt tuning subprocess")
    parser.add_argument("--session-id", required=True, help="Session ID")
    parser.add_argument("--config-file", required=True, help="Path to config JSON file")
    args = parser.parse_args()

    # Load config from file
    config_path = Path(args.config_file)
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        sys.exit(1)

    with open(config_path, "r", encoding="utf-8") as f:
        launch_config = json.load(f)

    run_tuning(
        session_id=args.session_id,
        config_dict=launch_config["config"],
        backtest_profile=launch_config["backtest_profile"],
        judge_config=launch_config["judge_config"],
        initial_prompt=launch_config["initial_prompt"],
        push_output_url=launch_config.get("push_output_url", ""),
    )
