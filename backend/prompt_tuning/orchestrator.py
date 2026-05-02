"""
Core orchestrator for Prompt Tuning.

Runs multi-round backtest-evaluate-optimize cycles.
"""

import asyncio
import hashlib
import json
import os
import sys
import time
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List, Callable, Any
from concurrent.futures import ThreadPoolExecutor

# Configure logging
logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from .models import (
    TuningSession,
    TuningRound,
    BacktestCaseResult,
    TuningRequest,
    ScoringWeights,
)
from .scoring import compute_composite_score, compute_round_averages
from .judge import JudgeLLMClient
from .final_context import (
    build_case_summary_context as build_final_judge_case_context,
)
from .state_manager import get_tuning_state_manager
from .session_manager import get_tuning_session_manager
from streaming.event_bus import get_event_bus
from streaming.sse_endpoint import EventDomain

# Import stop signal check from training.state_io
from training.state_io import is_stop_requested

# Import backtest environment and agent
from envs.backtest_env_factory import create_backtest_env
from agents.llm_agent import LLMAgent

# NOTE: run_backtest_with_env is imported inside _run_single_backtest to avoid circular import
# from api.routes.backtest import run_backtest_with_env

# Profile loader - inline to avoid circular import
# IMPORTANT: This should match the path in llm_config.py
# Path should be backend/config/llm_profiles, not project_root/config/llm_profiles
PROFILES_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config",
    "llm_profiles",
)

# Stock data directory - data is stored in backend/database/stockData
STOCK_DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "database", "stockData"
)

# Tuning state directory
TUNING_STATE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tuning_state"
)


def _check_stock_data_exists(stock_code: str) -> bool:
    """Check if stock data file exists."""
    data_file = os.path.join(STOCK_DATA_DIR, f"{stock_code}.csv")
    exists = os.path.exists(data_file)
    if not exists:
        print(f"[Backtest] ERROR: Stock data file not found: {data_file}")
        print(f"[Backtest] Checked path: {os.path.abspath(data_file)}")
    else:
        print(f"[Backtest] Stock data file found: {data_file}")
    return exists


def _load_profile(profile_id: str) -> Optional[dict]:
    """Load a profile from JSON file."""
    if not os.path.exists(PROFILES_DIR):
        return None
    profile_path = os.path.join(PROFILES_DIR, f"{profile_id}.json")
    if not os.path.exists(profile_path):
        return None
    try:
        with open(profile_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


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


class TuningOrchestrator:
        """Orchestrates multi-round prompt tuning cycles."""

        def __init__(
            self,
            session: TuningSession,
            backtest_profile: Dict,
            judge_config: Dict,
            progress_callback: Optional[Callable] = None,
        ):
            self.session = session
            self.backtest_profile = backtest_profile
            self.judge_config = judge_config
            self.progress_callback = progress_callback

            self.test_cases = session.config.get("test_cases", [])
            self.max_rounds = session.config.get("max_rounds", 5)
            self.weights = ScoringWeights(**session.config.get("scoring_weights", {}))
            self.verbose = session.config.get("verbose", False)

            # Judge client
            self.judge_client: Optional[JudgeLLMClient] = None

            # Flags
            self._should_stop = False

            # Shared thread pool for CPU-bound work (backtests, LLM calls)
            self._executor = ThreadPoolExecutor(max_workers=2)

            # Debounce state for _save_and_notify
            self._save_debounce_task: Optional[asyncio.Task] = None
            self._save_debounce_delay = 0.5  # seconds

            # Progress accounting: each non-final round has (n case analyses + 1 final synthesis).
            self._judge_steps_total = max(0, self.max_rounds - 1) * (len(self.test_cases) + 1)
            self._judge_steps_completed = 0

        def _shutdown_executor(self):
            """Shutdown the shared thread pool."""
            try:
                self._executor.shutdown(wait=False)
            except Exception:
                pass

        def _sanitize_config_for_log(self, config: Dict[str, Any]) -> Dict[str, Any]:
            """Sanitize config dict for logging by removing sensitive data."""
            result = config.copy()
            if result.get("api_key"):
                result["api_key"] = "***" + (
                    result["api_key"][-4:] if len(result["api_key"]) > 4 else ""
                )
            return result

        async def run(self):
            """Run the full tuning session."""
            try:
                logger.info(f"Starting tuning session: {self.session.session_id}")
                logger.info(
                    f"Config: max_rounds={self.max_rounds}, test_cases={len(self.test_cases)}, verbose={self.verbose}"
                )
                logger.info(
                    f"Weights: w_excess_return={self.weights.w_excess_return}, w_absolute_return={self.weights.w_absolute_return}, w_max_drawdown={self.weights.w_max_drawdown}"
                )

                self.session.status = "running"
                self.session.updated_at = datetime.now().isoformat()
                await self._save_and_notify()

                await self._broadcast(
                    "status",
                    {
                        "status": "running",
                        "progress_detail": "调优任务已启动，开始执行回测...",
                    },
                )

                # Initialize judge client
                # judge_config is already a resolved dict from resolve_judge_config()
                # Create a JudgeLLMConfig from the resolved dict to use its resolve_to_dict method
                logger.info(f"Initializing Judge LLM client...")
                logger.debug(
                    f"Received judge_config: {self._sanitize_config_for_log(self.judge_config)}"
                )

                from .models import JudgeLLMConfig

                judge_config_obj = JudgeLLMConfig(
                    **{
                        "profile_id": self.judge_config.get("profile_id"),
                        "api_base_url": self.judge_config.get("api_base_url", ""),
                        "api_key": self.judge_config.get("api_key", ""),
                        "model": self.judge_config.get("model", "Qwen3-Coder-Next"),
                        "temperature": self.judge_config.get("temperature", 0.3),
                        "max_tokens": self.judge_config.get("max_tokens", 262144),
                        "use_function_call": self.judge_config.get("use_function_call", True),
                        "max_tool_iterations": self.judge_config.get("max_tool_iterations", 10),
                    }
                )
                self.judge_client = JudgeLLMClient(judge_config_obj)

                # Debug: log judge config to verify (without exposing API key)
                logger.info(
                    f"Judge client initialized: api_base_url={self.judge_client.api_base_url}, "
                    f"model={self.judge_client.model}, has_api_key={bool(self.judge_client.api_key)}, "
                    f"use_function_call={getattr(self.judge_client, 'use_function_call', False)}, "
                    f"max_tool_iterations={getattr(self.judge_client, 'max_tool_iterations', 5)}"
                )

                # Start with initial prompt
                current_prompt = self.session.initial_prompt
                logger.info(f"Initial prompt length: {len(current_prompt)} chars")

                # Run rounds
                for round_num in range(self.max_rounds):
                    logger.info(
                        f"===== Round {round_num + 1}/{self.max_rounds} starting ====="
                    )
                    if self._check_cancelled():
                        logger.info(f"Session cancelled at round {round_num + 1}")
                        self.session.status = "cancelled"
                        break

                    round_state = TuningRound(
                        round_number=round_num,
                        system_prompt=current_prompt,
                        status="running_backtests",
                    )

                    self.session.current_round = round_num
                    self.session.rounds.append(round_state)

                    # Phase 1: Run backtests for all test cases
                    logger.info(
                        f"Round {round_num + 1}: Running backtests for {len(self.test_cases)} test cases..."
                    )
                    await self._run_backtests_for_round(round_state)
                    logger.info(f"Round {round_num + 1}: All backtests completed")

                    # Phase 2: Compute average scores
                    averages = compute_round_averages(round_state.backtest_results)
                    round_state.avg_composite_score = averages["avg_composite_score"]
                    round_state.avg_excess_return = averages["avg_excess_return"]
                    round_state.avg_absolute_return = averages["avg_absolute_return"]
                    round_state.avg_max_drawdown = averages["avg_max_drawdown"]
                    round_state.round_comparison_snapshot = (
                        self._build_round_comparison_snapshot(round_state)
                    )

                    # Phase 3: Update best record
                    if round_state.avg_composite_score > self.session.best_score:
                        self.session.best_score = round_state.avg_composite_score
                        self.session.best_round = round_num
                        self.session.best_prompt = current_prompt

                    round_state.status = "completed"
                    self._update_progress()
                    await self._save_and_notify()

                    # Verbose mode: send round details
                    if self.verbose:
                        await self._log_round_details(round_num)

                    await self._broadcast(
                        "round_complete",
                        {
                            "round": round_num,
                            "avg_score": round_state.avg_composite_score,
                            "avg_excess_return": round_state.avg_excess_return,
                            "avg_absolute_return": round_state.avg_absolute_return,
                            "avg_max_drawdown": round_state.avg_max_drawdown,
                            # Keep payload compact to avoid large websocket frames.
                            "results": [
                                r.to_dict(include_details=False)
                                for r in round_state.backtest_results
                            ],
                        },
                    )

                    # Phase 4: Judge LLM to optimize prompt (skip on last round)
                    if round_num < self.max_rounds - 1:
                        logger.info(
                            f"Round {round_num + 1}: Running per-case Judge analysis + final synthesis..."
                        )
                        round_state.status = "judging"
                        round_state.judge_case_analyses = []
                        round_state.judge_tool_calls = []
                        round_state.judge_final_tool_calls = []
                        self._update_progress()
                        await self._save_and_notify()

                        await self._broadcast(
                            "judging",
                            {"round": round_num, "phase": "case", "total_cases": len(round_state.backtest_results)},
                        )

                        total_cases = len(round_state.backtest_results)
                        failed_cases: List[Dict[str, Any]] = []
                        for case_idx, case_result in enumerate(round_state.backtest_results):
                            if self._check_cancelled():
                                logger.info(
                                    f"Session cancelled during case judge analysis, round={round_num + 1}, case={case_idx + 1}"
                                )
                                self.session.status = "cancelled"
                                break

                            stock_code = str(case_result.test_case.get("stock_code", "")).strip()
                            case_label = str(case_result.test_case.get("label", "")).strip()
                            self.session.progress_detail = (
                                f"第 {round_num + 1}/{self.max_rounds} 轮 - "
                                f"Judge分案分析 {case_idx + 1}/{total_cases}"
                                f"{f' ({stock_code})' if stock_code else ''}"
                            )
                            await self._save_and_notify()

                            await self._broadcast(
                                "judging_case_start",
                                {
                                    "round": round_num,
                                    "phase": "case",
                                    "case_index": case_idx,
                                    "total_cases": total_cases,
                                    "stock_code": stock_code,
                                    "label": case_label,
                                },
                            )

                            case_judge_result = await self._call_judge_case(
                                round_state=round_state,
                                current_prompt=current_prompt,
                                case_result=case_result,
                                case_index=case_idx,
                            )
                            failure_type = _resolve_case_failure_type(case_judge_result)
                            case_failed = bool(failure_type)
                            case_debug = case_judge_result.get("judge_debug", {}) or {}
                            if case_failed and isinstance(case_debug, dict) and not case_debug.get("failure_type"):
                                case_debug = dict(case_debug)
                                case_debug["failure_type"] = failure_type
                            case_entry = {
                                "case_index": case_idx,
                                "stock_code": stock_code,
                                "case_label": case_label,
                                "status": "failed" if case_failed else "completed",
                                "failure_type": failure_type,
                                "analysis": case_judge_result.get("analysis", ""),
                                "case_summary": case_judge_result.get("case_summary", {}),
                                "judge_debug": case_debug,
                                "timestamp": datetime.now().isoformat(),
                            }
                            round_state.judge_case_analyses.append(case_entry)
                            self._judge_steps_completed += 1
                            self._update_progress()
                            await self._save_and_notify()

                            await self._broadcast(
                                "judging_case_result",
                                {
                                    "round": round_num,
                                    "phase": "case",
                                    "case_index": case_idx,
                                    "total_cases": total_cases,
                                    "stock_code": stock_code,
                                    "label": case_label,
                                    "status": case_entry["status"],
                                    "analysis": case_entry["analysis"],
                                    "case_summary": case_entry["case_summary"],
                                    "has_error": case_failed,
                                    "error": failure_type if case_failed else None,
                                },
                            )
                            if case_failed:
                                failed_cases.append(
                                    {
                                        "case_index": case_idx,
                                        "stock_code": stock_code,
                                        "failure_type": failure_type or "case_analysis_unknown_failure",
                                    }
                                )

                        if self.session.status == "cancelled":
                            break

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
                            self._judge_steps_completed += 1
                            self._update_progress()
                            round_state.status = "completed"
                            await self._save_and_notify()
                            await self._broadcast(
                                "error",
                                {
                                    "round": round_num,
                                    "phase": "case",
                                    "message": "分案分析存在失败，已阻断本轮总评和Prompt更新",
                                    "failed_cases": failed_cases,
                                },
                            )
                            continue

                        self.session.progress_detail = f"第 {round_num + 1}/{self.max_rounds} 轮 - Judge汇总分析中..."
                        await self._save_and_notify()

                        await self._broadcast(
                            "judging_final",
                            {
                                "round": round_num,
                                "phase": "final",
                                "case_analyses_count": len(round_state.judge_case_analyses),
                            },
                        )
                        await self._broadcast("judging", {"round": round_num, "phase": "final"})

                        judge_result = await self._call_judge(
                            round_state=round_state,
                            current_prompt=current_prompt,
                            extra_context=self._build_case_summary_context(round_state),
                        )
                        self._judge_steps_completed += 1

                        if judge_result["new_prompt"]:
                            logger.info(
                                f"Round {round_num + 1}: Judge final synthesis returned new prompt (length={len(judge_result['new_prompt'])})"
                            )
                            judge_debug = judge_result.get("judge_debug", {}) or {}
                            round_state.judge_analysis = judge_result["analysis"]
                            round_state.judge_suggested_prompt = judge_result["new_prompt"]
                            round_state.judge_debug = judge_debug
                            current_prompt = judge_result["new_prompt"]

                            score_change = (
                                round_state.avg_composite_score
                                - self.session.rounds[round_num - 1].avg_composite_score
                                if round_num > 0
                                else 0.0
                            )
                            await self._broadcast(
                                "judge_result",
                                {
                                    "round": round_num,
                                    "phase": "final",
                                    "analysis": judge_result["analysis"],
                                    "new_prompt": judge_result["new_prompt"],
                                    "new_prompt_length": len(judge_result["new_prompt"]),
                                    "score_improvement": round(score_change, 4),
                                    "case_analyses_count": len(round_state.judge_case_analyses),
                                    "judge_debug_summary": judge_debug.get("tool_trace_summary"),
                                },
                            )
                        else:
                            logger.warning(
                                f"Round {round_num + 1}: Judge final synthesis failed, keeping current prompt"
                            )
                            debug_info = judge_result.get("judge_debug", {}) or {}
                            round_state.judge_debug = debug_info
                            debug_ref = (
                                f" [debug_ref={debug_info.get('failure_type')}]"
                                if debug_info.get("failure_type")
                                else ""
                            )
                            round_state.judge_analysis = (
                                f"Judge LLM 失败: {judge_result['analysis']}{debug_ref}"
                            )
                            round_state.judge_suggested_prompt = ""
                            await self._broadcast(
                                "error",
                                {
                                    "message": f"Judge LLM 失败，保持当前 prompt 继续下一轮",
                                },
                            )

                        # Restore status to completed after judging phase
                        round_state.status = "completed"
                        self._update_progress()
                        await self._save_and_notify()

                # Session completed
                if self.session.status != "cancelled":
                    logger.info(f"Session completed successfully")
                    logger.info(
                        f"Best round: {self.session.best_round}, Best score: {self.session.best_score:.4f}"
                    )
                    self.session.status = "completed"

                self.session.overall_progress_percent = 100.0
                self.session.progress_detail = "调优完成"
                await self._save_and_notify_immediate()

                await self._broadcast(
                    "completed",
                    {
                        "best_round": self.session.best_round,
                        "best_score": self.session.best_score,
                        "best_prompt": self.session.best_prompt,
                    },
                )

            except Exception as e:
                logger.error(f"Session failed with exception: {e}", exc_info=True)
                self.session.status = "failed"
                self.session.error_message = str(e)
                await self._save_and_notify_immediate()
                await self._broadcast("error", {"message": str(e)})
            finally:
                self._shutdown_executor()
                # Cancel any pending debounced save
                if self._save_debounce_task and not self._save_debounce_task.done():
                    self._save_debounce_task.cancel()
                    # Do a final synchronous save to ensure state is persisted
                    self._save_and_notify_sync()

        async def _run_backtests_for_round(self, round_state: TuningRound):
            """Run backtests for all test cases in a round (serial to avoid rate limiting)."""
            total_cases = len(self.test_cases)
            logger.info(
                f"Starting backtests for round {round_state.round_number + 1}: {total_cases} test cases"
            )

            for idx, tc in enumerate(self.test_cases):
                if self._check_cancelled():
                    logger.info(f"Backtest cancelled at case {idx + 1}/{total_cases}")
                    break

                logger.info(
                    f"Running backtest {idx + 1}/{total_cases}: {tc['stock_code']} ({tc['start_date']} ~ {tc['end_date']})"
                )

                result = BacktestCaseResult(
                    test_case=tc,
                    status="running",
                )
                round_state.backtest_results.append(result)

                self.session.progress_detail = (
                    f"第 {round_state.round_number + 1}/{self.max_rounds} 轮 - "
                    f"回测 {idx + 1}/{total_cases}: {tc['stock_code']} "
                    f"({tc['start_date']} ~ {tc['end_date']})"
                )
                self._update_progress()
                await self._save_and_notify()

                # Notify frontend that backtest is starting
                await self._broadcast(
                    "backtest_start",
                    {
                        "round": round_state.round_number,
                        "case_index": idx,
                        "total_cases": total_cases,
                        "stock_code": tc['stock_code'],
                        "status": "running",
                    },
                )

                # Update heartbeat
                self._update_heartbeat()

                await self._broadcast(
                    "progress",
                    {
                        "round": round_state.round_number,
                        "phase": "backtest",
                        "case_index": idx,
                        "total_cases": total_cases,
                        "detail": self.session.progress_detail,
                        "progress_detail": self.session.progress_detail,
                        "percent": self.session.overall_progress_percent,
                        "overall_progress_percent": self.session.overall_progress_percent,
                        "total_rounds": self.max_rounds,
                    },
                )

                # Run backtest in shared thread pool
                loop = asyncio.get_event_loop()
                backtest_result = await loop.run_in_executor(
                    self._executor,
                    self._run_single_backtest,
                    tc,
                    round_state.system_prompt,
                )

                # Update result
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
                        self.weights,
                    )
                    result.step_records = backtest_result.get("step_records", [])
                    result.step_io_index = backtest_result.get("step_io_index", {})
                    result.detailed_metrics = backtest_result.get("detailed_metrics", {})
                    result.prompt_snapshot = backtest_result.get("prompt_snapshot", {})
                    logger.info(
                        f"Backtest {idx + 1}/{total_cases} completed: total_return={result.total_return:.2f}%, score={result.composite_score:.4f}"
                    )
                else:
                    result.status = "failed"
                    result.error = backtest_result.get("error", "Unknown error")
                    logger.error(f"Backtest {idx + 1}/{total_cases} failed: {result.error}")

                await self._save_and_notify()

                await self._broadcast(
                    "backtest_complete",
                    {
                        "round": round_state.round_number,
                        "case_index": idx,
                        "total_cases": total_cases,
                        "status": result.status,
                        "metrics": result.metrics if result.status == "completed" else None,
                        "error": result.error if result.status == "failed" else None,
                    },
                )

        def _run_single_backtest(self, test_case: dict, system_prompt: str) -> dict:
            """Run a single backtest (synchronous, called in thread pool)."""
            stock_code = test_case["stock_code"]
            start_date = test_case["start_date"]
            end_date = test_case["end_date"]

            try:
                logger.info(f"===== Starting backtest for {stock_code} =====")
                logger.info(f"Date range: {start_date} to {end_date}")
                logger.info(f"System prompt length: {len(system_prompt)} chars")

                # Check if stock data file exists
                logger.debug(f"Checking stock data file...")
                if not _check_stock_data_exists(stock_code):
                    return {
                        "success": False,
                        "error": f"Stock data file not found: {stock_code}.csv in {STOCK_DATA_DIR}",
                    }

                # Create environment
                logger.debug(f"Creating environment...")
                env = create_backtest_env(
                    stock_code=stock_code,
                    seq_length=self.session.config.get("seq_length", 10),
                    initial_balance=self.session.config.get("initial_balance", 100000),
                    initial_stock_owned=self.session.config.get("initial_stock_owned", 0),
                    dataset="raw",
                    start_date=start_date,
                    end_date=end_date,
                )
                logger.debug(
                    f"Environment created: dates count={len(env.dates) if hasattr(env, 'dates') else 'N/A'}"
                )

                # Create LLM agent with custom system_prompt
                logger.debug(f"Creating LLM agent...")
                logger.debug(
                    f"Backtest API: {self.backtest_profile.get('api_base_url', 'N/A')}"
                )
                logger.debug(f"Backtest Model: {self.backtest_profile.get('model', 'N/A')}")
                logger.debug(f"Has API Key: {bool(self.backtest_profile.get('api_key'))}")

                llm_config = type(
                    "obj",
                    (object,),
                    {
                        "api_base_url": self.backtest_profile.get(
                            "api_base_url", "https://api.openai.com/v1"
                        ),
                        "api_key": self.backtest_profile.get("api_key", ""),
                        "model": self.backtest_profile.get("model", "gpt-4o-mini"),
                        "temperature": self.backtest_profile.get("temperature", 0.1),
                        "timeout": 300.0,
                        "max_retries": 3,
                        "system_prompt": system_prompt,
                        "include_history_days": self.backtest_profile.get(
                            "include_history_days", 30
                        ),
                    },
                )()

                agent = LLMAgent(llm_config=llm_config)
                logger.debug(f"LLM Agent created successfully")

                # Run backtest
                # NOTE: Import here to avoid circular import with api.routes
                try:
                    from api.routes.backtest import run_backtest_with_env
                except ImportError as e:
                    logger.error(f"Failed to import run_backtest_with_env: {e}")
                    return {
                        "success": False,
                        "error": f"Failed to import backtest module: {e}",
                    }

                request = type("obj", (object,), {"deterministic": True})()

                # Get date indices
                logger.debug(f"Calculating date indices...")
                start_idx, end_idx = self._date_range_to_indices(
                    env.dates,
                    test_case["start_date"],
                    test_case["end_date"],
                    env.seq_length,
                )
                logger.debug(
                    f"Date indices: start={start_idx}, end={end_idx}, total_steps={end_idx - start_idx + 1}"
                )

                logger.debug(f"Running backtest with {end_idx - start_idx + 1} steps...")
                result = run_backtest_with_env(
                    env=env,
                    agent=agent,
                    is_llm_agent=True,
                    checkpoint_input_dim=None,
                    start_idx=start_idx,
                    end_idx=end_idx,
                    request=request,
                )
                logger.debug(
                    f"Backtest completed: status={result.get('status', 'unknown')}"
                )

                if result["status"] == "success":
                    metrics = result["metrics"]
                    logger.info(
                        f"SUCCESS: total_return={metrics.get('total_return', 0):.2f}%, "
                        f"baseline_return={metrics.get('baseline_return', 0):.2f}%, "
                        f"max_drawdown={metrics.get('max_drawdown', 0):.2f}%"
                    )
                    detail_cfg = self._get_detail_capture_config()
                    step_records = self._build_step_records(
                        result.get("results", []),
                        agent.get_action_history(),
                        system_prompt,
                        detail_cfg,
                    )
                    detailed_metrics = self._build_detailed_metrics(metrics, step_records)
                    logger.info(f"===== Backtest completed successfully =====")
                    return {
                        "success": True,
                        "metrics": metrics,
                        "total_return": metrics.get("total_return", 0.0),
                        "buy_and_hold_return": metrics.get("baseline_return", 0.0),
                        "max_drawdown": metrics.get("max_drawdown", 0.0),
                        "step_records": step_records,
                        "step_io_index": self._build_step_io_index(step_records),
                        "detailed_metrics": detailed_metrics,
                        "prompt_snapshot": self._build_prompt_snapshot(
                            system_prompt, detail_cfg
                        ),
                    }
                else:
                    logger.error(f"FAILED: result status={result.get('status')}")
                    logger.error(f"Error: {result.get('error', 'Unknown error')}")
                    return {
                        "success": False,
                        "error": "Backtest failed",
                    }

            except Exception as e:
                logger.error(f"ERROR: Exception during backtest: {e}", exc_info=True)
                return {
                    "success": False,
                    "error": str(e),
                }

        def _build_case_summary_context(self, round_state: TuningRound) -> str:
            context, _ = build_final_judge_case_context(round_state.judge_case_analyses)
            return context

        async def _call_judge_case(
            self,
            round_state: TuningRound,
            current_prompt: str,
            case_result: BacktestCaseResult,
            case_index: int,
        ) -> dict:
            """Call Judge for a single case and return structured case summary."""
            logger.info(
                f"===== Calling Judge Case Analysis for round {round_state.round_number + 1}, case {case_index + 1} ====="
            )
            loop = asyncio.get_event_loop()
            tool_calls_list: List[Dict[str, Any]] = []
            stock_code = str(case_result.test_case.get("stock_code", "")).strip()
            if not isinstance(round_state.judge_tool_timeline, list):
                round_state.judge_tool_timeline = []

            def _append_timeline(entry: Dict[str, Any]):
                payload = dict(entry)
                payload.setdefault("phase", "case")
                payload.setdefault("case_index", case_index)
                payload.setdefault("stock_code", stock_code)
                payload.setdefault("timestamp", datetime.now().isoformat())
                round_state.judge_tool_timeline.append(payload)

            def _summarize_tool_result(result: Any) -> str:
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

            def on_tool_intent(intent_info):
                timestamp = intent_info.get("timestamp") or datetime.now().isoformat()
                planned_tools = intent_info.get("planned_tools") or []
                _append_timeline({
                    "type": "intent",
                    "iteration": intent_info.get("iteration"),
                    "assistant_pre_tool_text": intent_info.get("assistant_pre_tool_text", ""),
                    "planned_tools": planned_tools,
                    "planned_tool_names": [row.get("tool") for row in planned_tools if isinstance(row, dict)],
                    "phase": "case",
                    "timestamp": timestamp,
                })
                event_bus = get_event_bus()
                msg = {
                    "type": "judge_tool_intent",
                    "session_id": self.session.session_id,
                    "round": round_state.round_number,
                    "phase": "case",
                    "case_index": case_index,
                    "stock_code": stock_code,
                    "iteration": intent_info.get("iteration"),
                    "assistant_pre_tool_text": intent_info.get("assistant_pre_tool_text", ""),
                    "planned_tools": planned_tools,
                    "timestamp": timestamp,
                }
                event_bus.publish(self.session.session_id, "judge_tool_intent", msg)

            def on_tool_call(tool_info):
                tool_error = tool_info.get("error")
                timestamp = datetime.now().isoformat()
                call_record = {
                    "tool": tool_info.get("tool"),
                    "arguments": tool_info.get("arguments"),
                    "result": tool_info.get("result"),
                    "error": tool_error,
                    "result_summary": _summarize_tool_result(tool_info.get("result")),
                    "has_error": bool(tool_error),
                    "timestamp": timestamp,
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
                }
                tool_calls_list.append(call_record)
                _append_timeline({
                    "type": "tool_call",
                    "tool": call_record.get("tool"),
                    "arguments": call_record.get("arguments"),
                    "result_summary": call_record.get("result_summary"),
                    "has_error": call_record.get("has_error"),
                    "error": call_record.get("error"),
                    "iteration": call_record.get("iteration"),
                    "tool_call_id": call_record.get("tool_call_id"),
                    "latency_ms": call_record.get("latency_ms"),
                    "result_size_bytes": call_record.get("result_size_bytes"),
                    "candidate_steps": call_record.get("candidate_steps", []),
                    "called_get_step_details": call_record.get("called_get_step_details"),
                    "phase": "case",
                    "timestamp": timestamp,
                })
                event_bus = get_event_bus()
                msg = {
                    "type": "judge_tool_call",
                    "session_id": self.session.session_id,
                    "round": round_state.round_number,
                    "phase": "case",
                    "case_index": case_index,
                    "stock_code": stock_code,
                    "tool": tool_info.get("tool"),
                    "arguments": tool_info.get("arguments"),
                    "result_summary": call_record["result_summary"],
                    "has_error": call_record["has_error"],
                    "error": tool_error,
                    "tool_calls_count": len(tool_calls_list),
                    "iteration": call_record.get("iteration"),
                    "tool_call_id": call_record.get("tool_call_id"),
                    "latency_ms": call_record.get("latency_ms"),
                    "result_size_bytes": call_record.get("result_size_bytes"),
                    "candidate_steps": call_record.get("candidate_steps", []),
                    "called_get_step_details": call_record.get("called_get_step_details"),
                    "assistant_pre_tool_text": call_record.get("assistant_pre_tool_text", ""),
                    "timestamp": timestamp,
                }
                event_bus.publish(self.session.session_id, "judge_tool_call", msg)

            self._update_heartbeat()
            result = await loop.run_in_executor(
                self._executor,
                self.judge_client.call_case_analysis_with_tools,
                current_prompt,
                round_state,
                case_result.to_dict(include_details=False),
                self.weights,
                self.session.session_id,
                round_state.round_number,
                case_index,
                None,  # tools
                "auto",  # tool_choice
                self.judge_client.max_tool_iterations,
                3,  # max_retries
                on_tool_call,
                on_tool_intent,
            )
            self._update_heartbeat()

            if tool_calls_list:
                event_bus = get_event_bus()
                error_count = sum(1 for call in tool_calls_list if call.get("has_error"))
                success_count = len(tool_calls_list) - error_count
                decision_summary = (
                    (result.get("judge_debug", {}) or {}).get("tool_trace_summary")
                    if isinstance(result, dict)
                    else {}
                ) or {}
                _append_timeline({
                    "type": "tool_calls_complete",
                    "total_calls": len(tool_calls_list),
                    "success_calls": success_count,
                    "failed_calls": error_count,
                    "decision_summary": decision_summary,
                    "phase": "case",
                })
                complete_msg = {
                    "type": "judge_tool_calls_complete",
                    "session_id": self.session.session_id,
                    "round": round_state.round_number,
                    "phase": "case",
                    "case_index": case_index,
                    "stock_code": stock_code,
                    "tool_calls": tool_calls_list,
                    "total_calls": len(tool_calls_list),
                    "summary": {
                        "success_calls": success_count,
                        "failed_calls": error_count,
                        "total_calls": len(tool_calls_list),
                    },
                    "decision_summary": decision_summary,
                }
                event_bus.publish(self.session.session_id, "judge_tool_calls_complete", complete_msg)

            logger.info(
                f"Judge case call completed: round={round_state.round_number + 1}, case={case_index + 1}, has_summary={bool(result.get('case_summary'))}"
            )
            return result

        async def _call_judge(
            self,
            round_state: TuningRound,
            current_prompt: str,
            extra_context: str = "",
        ) -> dict:
            """Call Judge LLM for final synthesis and prompt optimization."""
            logger.info(
                f"===== Calling Judge Final Synthesis for round {round_state.round_number + 1} ====="
            )
            history_rounds = [
                r for r in self.session.rounds if r.round_number < round_state.round_number
            ]
            logger.debug(f"History rounds: {len(history_rounds)}")

            self._update_heartbeat()
            loop = asyncio.get_event_loop()
            tool_calls_list: List[Dict[str, Any]] = []
            if not isinstance(round_state.judge_tool_timeline, list):
                round_state.judge_tool_timeline = []

            def _append_timeline(entry: Dict[str, Any]):
                payload = dict(entry)
                payload.setdefault("phase", "final")
                payload.setdefault("timestamp", datetime.now().isoformat())
                round_state.judge_tool_timeline.append(payload)

            def _summarize_tool_result(result: Any) -> str:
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

            def on_tool_intent(intent_info):
                timestamp = intent_info.get("timestamp") or datetime.now().isoformat()
                planned_tools = intent_info.get("planned_tools") or []
                _append_timeline({
                    "type": "intent",
                    "iteration": intent_info.get("iteration"),
                    "assistant_pre_tool_text": intent_info.get("assistant_pre_tool_text", ""),
                    "planned_tools": planned_tools,
                    "planned_tool_names": [row.get("tool") for row in planned_tools if isinstance(row, dict)],
                    "phase": "final",
                    "timestamp": timestamp,
                })
                event_bus = get_event_bus()
                msg = {
                    "type": "judge_tool_intent",
                    "session_id": self.session.session_id,
                    "round": round_state.round_number,
                    "phase": "final",
                    "iteration": intent_info.get("iteration"),
                    "assistant_pre_tool_text": intent_info.get("assistant_pre_tool_text", ""),
                    "planned_tools": planned_tools,
                    "timestamp": timestamp,
                }
                event_bus.publish(self.session.session_id, "judge_tool_intent", msg)

            def on_tool_call(tool_info):
                tool_error = tool_info.get("error")
                timestamp = datetime.now().isoformat()
                call_record = {
                    "tool": tool_info.get("tool"),
                    "arguments": tool_info.get("arguments"),
                    "result": tool_info.get("result"),
                    "error": tool_error,
                    "result_summary": _summarize_tool_result(tool_info.get("result")),
                    "has_error": bool(tool_error),
                    "timestamp": timestamp,
                    "phase": "final",
                    "iteration": tool_info.get("iteration"),
                    "tool_call_id": tool_info.get("tool_call_id"),
                    "assistant_pre_tool_text": tool_info.get("assistant_pre_tool_text", ""),
                    "candidate_steps": tool_info.get("candidate_steps", []),
                    "called_get_step_details": bool(tool_info.get("called_get_step_details")),
                    "latency_ms": tool_info.get("latency_ms"),
                    "result_size_bytes": tool_info.get("result_size_bytes"),
                }
                tool_calls_list.append(call_record)
                round_state.judge_final_tool_calls = list(tool_calls_list)
                round_state.judge_tool_calls = list(tool_calls_list)
                _append_timeline({
                    "type": "tool_call",
                    "tool": call_record.get("tool"),
                    "arguments": call_record.get("arguments"),
                    "result_summary": call_record.get("result_summary"),
                    "has_error": call_record.get("has_error"),
                    "error": call_record.get("error"),
                    "iteration": call_record.get("iteration"),
                    "tool_call_id": call_record.get("tool_call_id"),
                    "latency_ms": call_record.get("latency_ms"),
                    "result_size_bytes": call_record.get("result_size_bytes"),
                    "candidate_steps": call_record.get("candidate_steps", []),
                    "called_get_step_details": call_record.get("called_get_step_details"),
                    "phase": "final",
                    "timestamp": timestamp,
                })
                event_bus = get_event_bus()
                msg = {
                    "type": "judge_tool_call",
                    "session_id": self.session.session_id,
                    "round": round_state.round_number,
                    "phase": "final",
                    "tool": tool_info.get("tool"),
                    "arguments": tool_info.get("arguments"),
                    "result_summary": call_record["result_summary"],
                    "has_error": call_record["has_error"],
                    "error": tool_error,
                    "tool_calls_count": len(tool_calls_list),
                    "iteration": call_record.get("iteration"),
                    "tool_call_id": call_record.get("tool_call_id"),
                    "latency_ms": call_record.get("latency_ms"),
                    "result_size_bytes": call_record.get("result_size_bytes"),
                    "candidate_steps": call_record.get("candidate_steps", []),
                    "called_get_step_details": call_record.get("called_get_step_details"),
                    "assistant_pre_tool_text": call_record.get("assistant_pre_tool_text", ""),
                    "timestamp": timestamp,
                }
                event_bus.publish(self.session.session_id, "judge_tool_call", msg)

            use_function_call = getattr(self.judge_client, "use_function_call", False)
            if use_function_call:
                logger.info("Using call_with_tools for final synthesis (function call enabled)")
                result = await loop.run_in_executor(
                    self._executor,
                    self.judge_client.call_with_tools,
                    current_prompt,
                    round_state,
                    history_rounds,
                    self.weights,
                    self.session.session_id,
                    round_state.round_number,
                    None,  # tools
                    "auto",  # tool_choice
                    self.judge_client.max_tool_iterations,
                    3,  # max_retries
                    on_tool_call,
                    extra_context,
                    on_tool_intent,
                )
                function_call_debug = result.get("judge_debug")

                if not result.get("new_prompt"):
                    logger.warning("Function call failed, falling back to call_judge (without tools)")
                    result = await loop.run_in_executor(
                        self._executor,
                        self.judge_client.call_judge,
                        current_prompt,
                        round_state,
                        history_rounds,
                        self.weights,
                        3,  # max_retries
                        self.session.session_id,
                        round_state.round_number,
                        extra_context,
                    )
                    if function_call_debug and not result.get("judge_debug"):
                        result["judge_debug"] = function_call_debug

                if tool_calls_list:
                    event_bus = get_event_bus()
                    error_count = sum(1 for call in tool_calls_list if call.get("has_error"))
                    success_count = len(tool_calls_list) - error_count
                    round_state.judge_final_tool_calls = list(tool_calls_list)
                    round_state.judge_tool_calls = list(tool_calls_list)
                    decision_summary = (
                        (result.get("judge_debug", {}) or {}).get("tool_trace_summary")
                        if isinstance(result, dict)
                        else {}
                    ) or {}
                    _append_timeline({
                        "type": "tool_calls_complete",
                        "total_calls": len(tool_calls_list),
                        "success_calls": success_count,
                        "failed_calls": error_count,
                        "decision_summary": decision_summary,
                        "phase": "final",
                    })
                    complete_msg = {
                        "type": "judge_tool_calls_complete",
                        "session_id": self.session.session_id,
                        "round": round_state.round_number,
                        "phase": "final",
                        "tool_calls": tool_calls_list,
                        "total_calls": len(tool_calls_list),
                        "summary": {
                            "success_calls": success_count,
                            "failed_calls": error_count,
                            "total_calls": len(tool_calls_list),
                        },
                        "decision_summary": decision_summary,
                    }
                    event_bus.publish(self.session.session_id, "judge_tool_calls_complete", complete_msg)
            else:
                logger.info("Using call_judge for final synthesis (function call disabled)")
                result = await loop.run_in_executor(
                    self._executor,
                    self.judge_client.call_judge,
                    current_prompt,
                    round_state,
                    history_rounds,
                    self.weights,
                    3,  # max_retries
                    self.session.session_id,
                    round_state.round_number,
                    extra_context,
                )

            self._update_heartbeat()
            logger.info(
                f"Judge final synthesis completed: has_new_prompt={bool(result.get('new_prompt'))}"
            )
            return result

        def _check_cancelled(self) -> bool:
            """Check if cancellation was requested.

            Checks both:
            1. File-based stop signal (works across processes)
            2. In-memory cancel flag (for same-process cancellation)
            """
            # Check file-based stop signal first (works across processes)
            if is_stop_requested(Path(TUNING_STATE_DIR), self.session.session_id):
                return True
            # Also check in-memory flag for same-process cancellation
            mgr = get_tuning_session_manager()
            return mgr.is_cancelled(self.session.session_id)

        def _update_heartbeat(self):
            """Update the last heartbeat timestamp for the current session."""
            mgr = get_tuning_session_manager()
            mgr.update_heartbeat(self.session.session_id)

        def _update_progress(self):
            """Update overall progress percentage."""
            total_backtests = self.max_rounds * len(self.test_cases)
            completed_backtests = sum(len(r.backtest_results) for r in self.session.rounds)
            judge_work = self._judge_steps_completed
            total_work = total_backtests + self._judge_steps_total
            if total_work <= 0:
                self.session.overall_progress_percent = 0.0
                return
            self.session.overall_progress_percent = min(
                100.0, round((completed_backtests + judge_work) / total_work * 100, 1)
            )

        def _save_and_notify_sync(self):
            """Save session state synchronously (for use in finally blocks / thread pool)."""
            state_mgr = get_tuning_state_manager()
            state_mgr.save_session(self.session)
            session_mgr = get_tuning_session_manager()
            session_mgr.set_session(self.session)

        async def _save_and_notify(self):
            """Save session state asynchronously with debouncing.

            Updates in-memory state immediately, debounces file I/O to reduce
            disk writes and prevent event loop blocking.
            """
            # Always update in-memory session state immediately
            session_mgr = get_tuning_session_manager()
            session_mgr.set_session(self.session)

            # Cancel previous pending save
            if self._save_debounce_task and not self._save_debounce_task.done():
                self._save_debounce_task.cancel()

            # Schedule debounced file write
            async def _debounced_save():
                await asyncio.sleep(self._save_debounce_delay)
                state_mgr = get_tuning_state_manager()
                await state_mgr.async_save_session(self.session)

            self._save_debounce_task = asyncio.create_task(_debounced_save())

        async def _save_and_notify_immediate(self):
            """Save session state immediately (no debouncing). Use for final/critical saves."""
            # Cancel any pending debounced save
            if self._save_debounce_task and not self._save_debounce_task.done():
                self._save_debounce_task.cancel()

            session_mgr = get_tuning_session_manager()
            session_mgr.set_session(self.session)

            # Immediate async file write
            state_mgr = get_tuning_state_manager()
            await state_mgr.async_save_session(self.session)

        async def _broadcast(self, msg_type: str, data: dict):
            """Broadcast message via Event Bus (SSE)."""
            event_bus = get_event_bus()
            msg = {
                "type": msg_type,
                "session_id": self.session.session_id,
                **data,
            }
            logger.debug(
                f"_broadcast: type={msg_type}, session_id={self.session.session_id}"
            )
            # Publish to EventBus for SSE consumers
            event_bus.publish(self.session.session_id, msg_type, msg)

        def _date_range_to_indices(
            self, dates: List[str], start_date: str, end_date: str, seq_length: int
        ):
            """Convert date range to indices."""

            def date_to_index(dates, target):
                target_dt = datetime.strptime(target, "%Y-%m-%d")
                for i, d in enumerate(dates):
                    try:
                        if datetime.strptime(d, "%Y-%m-%d") >= target_dt:
                            return i
                    except (ValueError, TypeError):
                        continue
                return len(dates) - 1

            start_idx = max(date_to_index(dates, start_date), seq_length)
            end_idx = min(date_to_index(dates, end_date), len(dates) - 1)
            return start_idx, end_idx

        def _get_detail_capture_config(self) -> Dict[str, Any]:
            cfg = self.session.config.get("detail_capture", {}) or {}
            return {
                "enabled": bool(cfg.get("enabled", True)),
                "capture_mode": str(cfg.get("capture_mode", "hybrid")),
                "persist_full_input_text": bool(cfg.get("persist_full_input_text", False)),
                "persist_full_output_text": bool(cfg.get("persist_full_output_text", True)),
                "prompt_max_chars": int(cfg.get("prompt_max_chars", 2000)),
                "reasoning_max_chars": int(cfg.get("reasoning_max_chars", 1000)),
                "step_sample_interval": int(cfg.get("step_sample_interval", 1)),
                "max_step_records": int(cfg.get("max_step_records", 500)),
            }

        def _trim_text(self, text: Optional[str], max_chars: int) -> str:
            if not text:
                return ""
            if len(text) <= max_chars:
                return text
            return text[:max_chars]

        def _build_prompt_snapshot(
            self, system_prompt: str, detail_cfg: Dict[str, Any]
        ) -> Dict[str, Any]:
            if not detail_cfg.get("enabled", False):
                return {}
            prompt_max_chars = max(100, detail_cfg.get("prompt_max_chars", 2000))
            preview_text = self._trim_text(system_prompt, min(500, prompt_max_chars))
            full_text = self._trim_text(system_prompt, prompt_max_chars)
            prompt_len = len(system_prompt or "")
            return {
                "length": prompt_len,
                "sha256": hashlib.sha256((system_prompt or "").encode("utf-8")).hexdigest()
                if system_prompt
                else "",
                "preview": preview_text,
                "full_prompt": full_text,
                "prompt_truncated": len(full_text) < prompt_len,
            }

        def _build_step_records(
            self,
            raw_results: List[Dict[str, Any]],
            action_history: List[Dict[str, Any]],
            system_prompt: str,
            detail_cfg: Dict[str, Any],
        ) -> List[Dict[str, Any]]:
            if not detail_cfg.get("enabled", False):
                return []

            def _stable_hash(payload: Dict[str, Any]) -> str:
                try:
                    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
                except Exception:
                    serialized = str(payload)
                return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

            reasoning_max_chars = max(100, detail_cfg.get("reasoning_max_chars", 1000))
            prompt_max_chars = max(100, detail_cfg.get("prompt_max_chars", 2000))
            sample_interval = max(1, int(detail_cfg.get("step_sample_interval", 1)))
            max_step_records = max(1, int(detail_cfg.get("max_step_records", 500)))
            persist_full_output_text = bool(detail_cfg.get("persist_full_output_text", True))
            action_map = {
                int(item.get("step", 0)) - 1: item
                for item in action_history
                if isinstance(item, dict) and item.get("step") is not None
            }
            prompt_hash = (
                hashlib.sha256((system_prompt or "").encode("utf-8")).hexdigest()
                if system_prompt
                else ""
            )
            prompt_preview = self._trim_text(system_prompt, min(prompt_max_chars, 500))

            total_steps = len(raw_results)
            sampled_indices: List[int] = list(range(0, total_steps, sample_interval))
            if total_steps > 0 and sampled_indices and sampled_indices[-1] != total_steps - 1:
                sampled_indices.append(total_steps - 1)
            elif total_steps > 0 and not sampled_indices:
                sampled_indices = [total_steps - 1]

            if len(sampled_indices) > max_step_records:
                # Down-sample uniformly while preserving the final step.
                stride = (len(sampled_indices) - 1) / max(1, (max_step_records - 1))
                compacted = []
                for i in range(max_step_records - 1):
                    compacted.append(sampled_indices[int(round(i * stride))])
                compacted.append(sampled_indices[-1])
                sampled_indices = sorted(set(compacted))

            step_records: List[Dict[str, Any]] = []
            for local_step in sampled_indices:
                row = raw_results[local_step]
                llm_rec = action_map.get(local_step, {})
                asset = float(row.get("asset", 0.0) or 0.0)
                baseline_asset = float(row.get("baseline_asset", 0.0) or 0.0)
                gap = asset - baseline_asset
                gap_pct = (gap / baseline_asset * 100.0) if baseline_asset else 0.0
                market_data = {
                    "open": row.get("open"),
                    "close": row.get("close"),
                    "high": row.get("high"),
                    "low": row.get("low"),
                    "volume": row.get("volume"),
                }
                account_state = {
                    "balance": row.get("balance"),
                    "stock_owned": row.get("stock_owned"),
                    "asset": asset,
                    "baseline_asset": baseline_asset,
                    "asset_change": row.get("asset_change"),
                }
                action_data = {
                    "raw_action": row.get("action"),
                    "type": row.get("action_type"),
                    "description": row.get("action_description"),
                    "percentage": row.get("action_percentage"),
                    "trade_shares": row.get("trade_shares"),
                    "trade_value": row.get("trade_value"),
                    "uncertainty": row.get("uncertainty"),
                    "confidence_level": row.get("confidence_level"),
                    "confidence_note": row.get("confidence_note"),
                }
                raw_output = str(llm_rec.get("raw_output") or llm_rec.get("reasoning") or "")
                if persist_full_output_text:
                    raw_output_saved = raw_output
                    raw_output_truncated = False
                else:
                    raw_output_saved = self._trim_text(raw_output, reasoning_max_chars)
                    raw_output_truncated = len(raw_output_saved) < len(raw_output)
                parsed_reasoning = str(llm_rec.get("parsed_reasoning") or llm_rec.get("reasoning") or "")
                parsed_action_raw = llm_rec.get("parsed_action")
                try:
                    parsed_action = (
                        float(parsed_action_raw)
                        if parsed_action_raw is not None
                        else None
                    )
                except (TypeError, ValueError):
                    parsed_action = None
                parse_status = str(llm_rec.get("parse_status") or "unknown")
                parse_note = str(llm_rec.get("parse_note") or "")

                data_signature = _stable_hash({
                    "date": row.get("date"),
                    "index": row.get("index", local_step),
                    "market_data": market_data,
                })
                state_signature = _stable_hash({
                    "date": row.get("date"),
                    "market_data": market_data,
                    "account_state": account_state,
                    "action": action_data,
                })

                step_records.append(
                    {
                        "step": local_step,
                        "index": row.get("index", local_step),
                        "date": row.get("date"),
                        "market_data": market_data,
                        "account_state": account_state,
                        "action": action_data,
                        # Backward-compatible projection for legacy APIs/UI.
                        "output": {
                            "reasoning": self._trim_text(parsed_reasoning, reasoning_max_chars),
                            "raw_text_available": bool(raw_output_saved),
                            "raw_text_truncated": raw_output_truncated,
                        },
                        "llm_output": {
                            "raw_text": raw_output_saved,
                            "parsed_action": parsed_action,
                            "parsed_reasoning": parsed_reasoning,
                            "parse_status": parse_status,
                            "parse_note": parse_note,
                            "raw_text_truncated": raw_output_truncated,
                        },
                        "input_fingerprint": {
                            "system_prompt_hash": prompt_hash,
                            "prompt_builder_signature": "llm_prompt_builder_hybrid_v1",
                            "data_signature": data_signature,
                            "state_signature": state_signature,
                        },
                        "relative_performance": {
                            "asset_gap": gap,
                            "asset_gap_pct": gap_pct,
                            "is_underperform": gap < 0,
                        },
                        "prompt_ref": {
                            "system_prompt_hash": prompt_hash,
                            "system_prompt_preview": prompt_preview,
                        },
                    }
                )

            return step_records

        def _build_step_io_index(
            self, step_records: List[Dict[str, Any]]
        ) -> Dict[str, Any]:
            if not step_records:
                return {
                    "by_step": {},
                    "first_underperform_step": None,
                    "worst_gap_step": None,
                }

            by_step = {str(row["step"]): idx for idx, row in enumerate(step_records)}
            under_steps = [
                row["step"]
                for row in step_records
                if row.get("relative_performance", {}).get("is_underperform")
            ]
            worst_row = min(
                step_records,
                key=lambda item: item.get("relative_performance", {}).get("asset_gap", 0.0),
            )
            return {
                "by_step": by_step,
                "first_underperform_step": under_steps[0] if under_steps else None,
                "worst_gap_step": worst_row.get("step"),
            }

        def _build_detailed_metrics(
            self, metrics: Dict[str, Any], step_records: List[Dict[str, Any]]
        ) -> Dict[str, Any]:
            detail = dict(metrics or {})
            if not step_records:
                detail.update(
                    {
                        "detail_available": False,
                        "underperform_steps": 0,
                        "first_underperform_step": None,
                    }
                )
                return detail

            under_rows = [
                r
                for r in step_records
                if r.get("relative_performance", {}).get("is_underperform")
            ]
            detail["detail_available"] = True
            detail["steps_total"] = len(step_records)
            detail["underperform_steps"] = len(under_rows)
            detail["first_underperform_step"] = (
                under_rows[0]["step"] if under_rows else None
            )
            detail["underperform_ratio"] = (
                round(len(under_rows) / len(step_records), 4) if step_records else 0.0
            )
            detail["worst_gap_asset"] = round(
                min(
                    r.get("relative_performance", {}).get("asset_gap", 0.0)
                    for r in step_records
                ),
                4,
            )
            detail["best_gap_asset"] = round(
                max(
                    r.get("relative_performance", {}).get("asset_gap", 0.0)
                    for r in step_records
                ),
                4,
            )
            return detail

        def _build_round_comparison_snapshot(
            self, round_state: TuningRound
        ) -> Dict[str, Any]:
            history_rounds = [
                r
                for r in self.session.rounds
                if r.round_number < round_state.round_number and r.status == "completed"
            ]
            if not history_rounds:
                return {}

            best_prev = max(history_rounds, key=lambda item: item.avg_composite_score)
            return {
                "previous_best_round": best_prev.round_number,
                "previous_best_score": best_prev.avg_composite_score,
                "current_score": round_state.avg_composite_score,
                "score_delta": round(
                    round_state.avg_composite_score - best_prev.avg_composite_score, 6
                ),
                "excess_return_delta": round(
                    round_state.avg_excess_return - best_prev.avg_excess_return, 6
                ),
                "absolute_return_delta": round(
                    round_state.avg_absolute_return - best_prev.avg_absolute_return, 6
                ),
                "max_drawdown_delta": round(
                    round_state.avg_max_drawdown - best_prev.avg_max_drawdown, 6
                ),
            }

        async def _log_round_details(self, round_num: int):
            """输出单轮详细信息到 WebSocket。

            当 verbose=True 时，在每轮完成后发送详细数据，包括：
            - 当前 prompt
            - 所有回测结果
            - 平均得分
            - Judge 分析
            - 新 prompt 建议
            - 是否为最佳轮次
            """
            if round_num >= len(self.session.rounds):
                return

            round_data = self.session.rounds[round_num]

            detail_msg = {
                "type": "round_detail",
                "round": round_num,
                "current_prompt": round_data.system_prompt,
                "current_prompt_length": len(round_data.system_prompt),
                "current_prompt_preview": round_data.system_prompt[:500]
                if round_data.system_prompt
                else "",
                "backtest_results": [r.to_dict() for r in round_data.backtest_results],
                "avg_score": round_data.avg_composite_score,
                "avg_excess_return": round_data.avg_excess_return,
                "avg_absolute_return": round_data.avg_absolute_return,
                "avg_max_drawdown": round_data.avg_max_drawdown,
                "judge_analysis": round_data.judge_analysis,
                "new_prompt": round_data.judge_suggested_prompt,
                "new_prompt_length": len(round_data.judge_suggested_prompt),
                "judge_tool_calls": round_data.judge_tool_calls,
                "judge_final_tool_calls": round_data.judge_final_tool_calls,
                "judge_case_analyses": round_data.judge_case_analyses,
                "is_best": (round_num == self.session.best_round),
                "round_comparison": round_data.round_comparison_snapshot,
            }

            await self._broadcast("round_detail", detail_msg)
