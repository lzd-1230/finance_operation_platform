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
from datetime import datetime
from pathlib import Path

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
from prompt_tuning.state_manager import get_tuning_state_manager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("tune_process")

STATE_DIR = Path("./tuning_state")


def update_tuning_state(session_id: str, session: TuningSession):
    """Write tuning session state to disk (atomic)."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state_file = STATE_DIR / f"{session_id}.json"
    data = session.to_dict()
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
            max_tokens=judge_config.get("max_tokens", 8192),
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
                status="running_backtests",
            )
            session.current_round = round_num
            session.rounds.append(round_state)
            session.progress_detail = (
                f"第 {round_num + 1}/{max_rounds} 轮 - 开始回测..."
            )
            _update_progress(session, max_rounds, test_cases)
            update_tuning_state(session_id, session)

            # Phase 1: Run backtests (synchronous)
            _run_backtests_sync(
                session,
                round_state,
                test_cases,
                current_prompt,
                backtest_profile,
                config_dict,
                _temp_orchestrator,
                weights,
                max_rounds,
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

            round_state.status = "completed"
            _update_progress(session, max_rounds, test_cases)
            update_tuning_state(session_id, session)

            # Phase 4: Judge (skip on last round)
            if round_num < max_rounds - 1:
                if stop_requested(session_id):
                    session.status = "cancelled"
                    session.cancel_requested = True
                    break

                logger.info(
                    f"[{session_id}] Round {round_num + 1}: Calling Judge LLM..."
                )
                round_state.status = "judging"
                session.progress_detail = (
                    f"第 {round_num + 1}/{max_rounds} 轮 - Judge LLM 分析中..."
                )
                _update_progress(session, max_rounds, test_cases)
                update_tuning_state(session_id, session)

                history_rounds = [
                    r
                    for r in session.rounds
                    if r.round_number < round_state.round_number
                ]

                # 工具调用记录列表
                tool_calls_list = []

                def on_tool_call(tool_info):
                    """回调函数：记录并广播工具调用"""
                    tool_calls_list.append(
                        {
                            "tool": tool_info.get("tool"),
                            "arguments": tool_info.get("arguments"),
                            "timestamp": datetime.now().isoformat(),
                        }
                    )
                    # 广播工具调用事件
                    from streaming.event_bus import get_event_bus

                    event_bus = get_event_bus()
                    msg = {
                        "type": "judge_tool_call",
                        "session_id": session_id,
                        "round": round_state.round_number,
                        "tool": tool_info.get("tool"),
                        "arguments": tool_info.get("arguments"),
                        "tool_calls_count": len(tool_calls_list),
                        "timestamp": datetime.now().isoformat(),
                    }
                    event_bus.publish(session_id, "judge_tool_call", msg)

                # 使用 call_with_tools 支持function call
                judge_result = judge_client.call_with_tools(
                    current_prompt,
                    round_state,
                    history_rounds,
                    weights,
                    session_id,
                    round_state.round_number,
                    None,  # tools - use default
                    "auto",  # tool_choice
                    5,  # max_tool_iterations
                    3,  # max_retries
                    on_tool_call,  # callback
                )

                # 工具调用完成后广播
                if tool_calls_list:
                    round_state.judge_tool_calls = tool_calls_list
                    from streaming.event_bus import get_event_bus

                    event_bus = get_event_bus()
                    complete_msg = {
                        "type": "judge_tool_calls_complete",
                        "session_id": session_id,
                        "round": round_state.round_number,
                        "tool_calls": tool_calls_list,
                        "total_calls": len(tool_calls_list),
                    }
                    event_bus.publish(
                        session_id, "judge_tool_calls_complete", complete_msg
                    )

                if judge_result.get("new_prompt"):
                    logger.info(
                        f"[{session_id}] Round {round_num + 1}: Got new prompt "
                        f"(length={len(judge_result['new_prompt'])})"
                    )
                    round_state.judge_analysis = judge_result["analysis"]
                    round_state.judge_suggested_prompt = judge_result["new_prompt"]
                    current_prompt = judge_result["new_prompt"]
                else:
                    logger.warning(
                        f"[{session_id}] Round {round_num + 1}: Judge failed, keeping current prompt"
                    )
                    round_state.judge_analysis = (
                        f"Judge LLM 失败: {judge_result.get('analysis', 'Unknown')}"
                    )
                    round_state.judge_suggested_prompt = ""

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


def _update_progress(session: TuningSession, max_rounds: int, test_cases: list):
    """Update overall progress percentage."""
    total_backtests = max_rounds * len(test_cases)
    completed_backtests = sum(len(r.backtest_results) for r in session.rounds)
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
    )
