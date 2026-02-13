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
from .state_manager import get_tuning_state_manager
from .session_manager import get_tuning_session_manager
from streaming.event_bus import get_event_bus
from streaming.sse_endpoint import EventDomain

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
                    "max_tokens": self.judge_config.get("max_tokens", 8192),
                }
            )
            self.judge_client = JudgeLLMClient(judge_config_obj)

            # Debug: log judge config to verify (without exposing API key)
            logger.info(
                f"Judge client initialized: api_base_url={self.judge_client.api_base_url}, "
                f"model={self.judge_client.model}, has_api_key={bool(self.judge_client.api_key)}"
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
                        f"Round {round_num + 1}: Calling Judge LLM to optimize prompt..."
                    )
                    round_state.status = "judging"
                    self._update_progress()
                    await self._save_and_notify()

                    await self._broadcast("judging", {"round": round_num})

                    judge_result = await self._call_judge(round_state, current_prompt)

                    if judge_result["new_prompt"]:
                        logger.info(
                            f"Round {round_num + 1}: Judge returned new prompt (length={len(judge_result['new_prompt'])})"
                        )
                        round_state.judge_analysis = judge_result["analysis"]
                        round_state.judge_suggested_prompt = judge_result["new_prompt"]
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
                                "analysis": judge_result["analysis"],
                                "new_prompt": judge_result["new_prompt"],
                                "new_prompt_length": len(judge_result["new_prompt"]),
                                "score_improvement": round(score_change, 4),
                            },
                        )
                    else:
                        # Judge failed, keep current prompt
                        logger.warning(
                            f"Round {round_num + 1}: Judge failed, keeping current prompt"
                        )
                        round_state.judge_analysis = (
                            f"Judge LLM 失败: {judge_result['analysis']}"
                        )
                        round_state.judge_suggested_prompt = ""
                        await self._broadcast(
                            "error",
                            {
                                "message": f"Judge LLM 失败，保持当前 prompt 继续下一轮",
                            },
                        )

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

    async def _call_judge(self, round_state: TuningRound, current_prompt: str) -> dict:
        """Call Judge LLM to analyze and optimize prompt."""
        logger.info(
            f"===== Calling Judge LLM for round {round_state.round_number + 1} ====="
        )
        history_rounds = [
            r for r in self.session.rounds if r.round_number < round_state.round_number
        ]
        logger.debug(f"History rounds: {len(history_rounds)}")

        # Update heartbeat before Judge call
        self._update_heartbeat()

        # Run in shared thread pool to avoid blocking
        loop = asyncio.get_event_loop()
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
        )

        # Update heartbeat after Judge call
        self._update_heartbeat()

        logger.info(
            f"Judge LLM call completed: has_new_prompt={bool(result.get('new_prompt'))}"
        )
        return result

    def _check_cancelled(self) -> bool:
        """Check if cancellation was requested."""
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
        # Judge phases add extra work
        judge_work = max(0, self.session.current_round) * 0.5
        total_work = total_backtests + (self.max_rounds - 1) * 0.5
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
            "enabled": bool(cfg.get("enabled", False)),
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
        return {
            "length": len(system_prompt or ""),
            "sha256": hashlib.sha256((system_prompt or "").encode("utf-8")).hexdigest()
            if system_prompt
            else "",
            "preview": self._trim_text(system_prompt, min(500, prompt_max_chars)),
            "full_prompt": self._trim_text(system_prompt, prompt_max_chars),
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

        reasoning_max_chars = max(100, detail_cfg.get("reasoning_max_chars", 1000))
        prompt_max_chars = max(100, detail_cfg.get("prompt_max_chars", 2000))
        sample_interval = max(1, int(detail_cfg.get("step_sample_interval", 1)))
        max_step_records = max(1, int(detail_cfg.get("max_step_records", 500)))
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

            step_records.append(
                {
                    "step": local_step,
                    "index": row.get("index", local_step),
                    "date": row.get("date"),
                    "market_data": {
                        "open": row.get("open"),
                        "close": row.get("close"),
                        "high": row.get("high"),
                        "low": row.get("low"),
                        "volume": row.get("volume"),
                    },
                    "account_state": {
                        "balance": row.get("balance"),
                        "stock_owned": row.get("stock_owned"),
                        "asset": asset,
                        "baseline_asset": baseline_asset,
                        "asset_change": row.get("asset_change"),
                    },
                    "action": {
                        "raw_action": row.get("action"),
                        "type": row.get("action_type"),
                        "description": row.get("action_description"),
                        "percentage": row.get("action_percentage"),
                        "trade_shares": row.get("trade_shares"),
                        "trade_value": row.get("trade_value"),
                        "uncertainty": row.get("uncertainty"),
                        "confidence_level": row.get("confidence_level"),
                        "confidence_note": row.get("confidence_note"),
                    },
                    "output": {
                        "reasoning": self._trim_text(
                            llm_rec.get("reasoning", ""), reasoning_max_chars
                        ),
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
            "is_best": (round_num == self.session.best_round),
            "round_comparison": round_data.round_comparison_snapshot,
        }

        await self._broadcast("round_detail", detail_msg)
