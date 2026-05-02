"""
Data models for the Prompt Tuning module.

Pydantic models for API requests and dataclasses for internal state.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


# --- Pydantic Request Models ---


class TestCase(BaseModel):
    """A single backtest test case for prompt evaluation."""

    stock_code: str = Field(..., description="Stock code, e.g. '000001'")
    start_date: str = Field(..., description="Start date in YYYY-MM-DD format")
    end_date: str = Field(..., description="End date in YYYY-MM-DD format")
    label: str = Field(default="", description="Optional label, e.g. '牛市阶段'")


class JudgeLLMConfig(BaseModel):
    """Configuration for the Judge LLM that analyzes results and optimizes prompts."""

    profile_id: Optional[str] = Field(
        default=None, description="Reuse existing LLM Profile"
    )
    api_base_url: str = Field(default="", description="Or inline API base URL")
    api_key: str = Field(default="", description="API key (if inline)")
    model: str = Field(default="Qwen3-Coder-Next", description="Model name")
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_tokens: int = Field(default=262144, ge=256, le=262144)
    use_function_call: bool = Field(
        default=True, description="Enable function call for Judge to analyze backtest results"
    )
    max_tool_iterations: int = Field(
        default=5, ge=1, le=10, description="Maximum tool call iterations for function call mode"
    )

    def resolve_to_dict(self, profile_loader=None) -> dict:
        """
        解析配置为字典。

        优先级：
        1. 如果 self.profile_id 存在，使用 profile_loader 加载Profile数据
        2. 使用内联字段（api_base_url, api_key, model, temperature, max_tokens）
        3. 合并两者，内联字段覆盖Profile字段

        Args:
            profile_loader: 可选的回调函数，用于加载Profile数据。
                          如果为None，尝试直接从llm_config模块导入。

        Returns:
            dict: 合并后的配置字典
        """
        # 转换为字典格式 - 区分内联配置和默认值
        # 只有当 profile_id 为 None 时，才认为其他字段是内联配置
        inline_config = {}

        if self.profile_id:
            # 使用 profile_id，其他字段都是默认值，不覆盖 Profile
            inline_config["profile_id"] = self.profile_id
        else:
            # 不使用 profile_id，所有字段都是内联配置
            inline_config["api_base_url"] = self.api_base_url
            inline_config["api_key"] = self.api_key
            inline_config["model"] = self.model
            inline_config["temperature"] = self.temperature
            inline_config["max_tokens"] = self.max_tokens

        if profile_loader is None:
            # 尝试从llm_config模块导入
            try:
                from api.routes.llm_config import resolve_judge_config

                return resolve_judge_config(inline_config)
            except ImportError:
                # 如果导入失败，使用简单的默认逻辑
                return self._simple_resolve()
        else:
            # 使用提供的profile_loader
            return self._resolve_with_loader(inline_config, profile_loader)

    def _resolve_with_loader(self, inline_config: dict, profile_loader) -> dict:
        """使用profile_loader解析配置。"""
        result = {}

        # Step 1: 如果有 profile_id，从Profile加载配置
        profile_id = inline_config.get("profile_id")
        if profile_id:
            profile = profile_loader(profile_id)
            if profile:
                # 从Profile读取配置，确保模型字段被正确获取
                model_from_profile = profile.get("model", "")
                result = {
                    "api_base_url": profile.get(
                        "api_base_url", "https://api.openai.com/v1"
                    ),
                    "api_key": profile.get("api_key", ""),
                    "model": model_from_profile if model_from_profile else "Qwen3-Coder-Next",
                    "temperature": profile.get("temperature", 0.3),
                    "include_history_days": profile.get("include_history_days", 30),
                    "max_tokens": profile.get("max_tokens", 262144),
                }
                print(
                    f"[JudgeLLMConfig] Loaded profile '{profile_id}': model={result['model']}, api_base_url={result['api_base_url']}"
                )
            else:
                # Profile not found, use defaults
                print(
                    f"[JudgeLLMConfig] Warning: Profile '{profile_id}' not found, using defaults"
                )
                result = {
                    "api_base_url": "https://api.openai.com/v1",
                    "api_key": "",
                    "model": "Qwen3-Coder-Next",
                    "temperature": 0.3,
                    "include_history_days": 30,
                    "max_tokens": 262144,
                }
        else:
            # 没有profile_id，使用内联配置
            result = {
                "api_base_url": inline_config.get(
                    "api_base_url", "https://api.openai.com/v1"
                ),
                "api_key": inline_config.get("api_key", ""),
                "model": inline_config.get("model", "Qwen3-Coder-Next"),
                "temperature": inline_config.get("temperature", 0.3),
                "max_tokens": inline_config.get("max_tokens", 262144),
                "include_history_days": 30,
            }

        # Step 2: 如果同时提供了profile_id和内联配置，内联配置覆盖Profile
        # 但我们的逻辑是：有profile_id时就没有内联配置，反之亦然
        # 所以这一步主要是处理profile_id不存在的情况

        if profile_id:
            result["profile_id"] = profile_id

        return result

    def _simple_resolve(self) -> dict:
        """简单的配置解析，不使用profile_loader。"""
        result = {
            "api_base_url": self.api_base_url or "https://api.openai.com/v1",
            "api_key": self.api_key,
            "model": self.model or "Qwen3-Coder-Next",
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.profile_id:
            result["profile_id"] = self.profile_id
        return result


class ScoringWeights(BaseModel):
    """Weights for the composite scoring formula."""

    w_excess_return: float = Field(
        default=0.4, ge=0.0, le=1.0, description="Weight for excess return"
    )
    w_absolute_return: float = Field(
        default=0.3, ge=0.0, le=1.0, description="Weight for absolute return"
    )
    w_max_drawdown: float = Field(
        default=0.3, ge=0.0, le=1.0, description="Weight for max drawdown"
    )


class DetailCaptureConfig(BaseModel):
    """Capture policy for step-level backtest details."""

    enabled: bool = Field(
        default=True, description="Whether to persist step-level details"
    )
    capture_mode: str = Field(
        default="hybrid",
        description="Capture mode: hybrid (minimal input snapshot + full output text)",
    )
    persist_full_input_text: bool = Field(
        default=False, description="Persist full per-step input prompt text"
    )
    persist_full_output_text: bool = Field(
        default=True, description="Persist full per-step LLM output text"
    )
    prompt_max_chars: int = Field(
        default=2000, ge=200, le=20000, description="Max chars kept per prompt text"
    )
    reasoning_max_chars: int = Field(
        default=1000, ge=100, le=10000, description="Max chars kept per reasoning text"
    )
    step_sample_interval: int = Field(
        default=1,
        ge=1,
        le=100,
        description="Keep one step detail every N steps when detail capture is enabled",
    )
    max_step_records: int = Field(
        default=500,
        ge=50,
        le=5000,
        description="Hard cap for persisted step records per backtest case",
    )


class TuningRequest(BaseModel):
    """Request to start a prompt tuning session."""

    test_cases: List[TestCase] = Field(..., min_length=1, max_length=20)
    backtest_profile_id: str = Field(..., description="LLM Profile ID to tune")
    judge_config: JudgeLLMConfig = Field(default_factory=JudgeLLMConfig)
    max_rounds: int = Field(default=5, ge=1, le=100)
    case_parallelism: int = Field(
        default=4,
        ge=1,
        le=8,
        description="Max number of backtest cases processed in parallel per round",
    )
    rollback_threshold: int = Field(default=5, ge=1, le=20, description="Number of consecutive score declines before triggering rollback")
    initial_system_prompt: Optional[str] = Field(
        default=None,
        description="Override initial system prompt (if None, uses profile's prompt)",
    )
    scoring_weights: ScoringWeights = Field(default_factory=ScoringWeights)
    seq_length: int = Field(
        default=10, ge=1, le=100, description="Sequence length for backtest env"
    )
    initial_balance: float = Field(
        default=100000, gt=0, description="Initial balance for backtest"
    )
    initial_stock_owned: int = Field(
        default=0, ge=0, description="Initial stock holdings"
    )
    deterministic: bool = Field(default=True, description="Use deterministic policy")
    detail_capture: DetailCaptureConfig = Field(default_factory=DetailCaptureConfig)
    verbose: bool = Field(
        default=False, description="Enable verbose logging with round details"
    )


class QuickTestRequest(BaseModel):
    """Request for quick test mode with preset configuration."""

    backtest_profile_id: str = Field(..., description="LLM Profile ID to tune")
    judge_profile_id: str = Field(..., description="Judge LLM Profile ID")


class ApplyBestPromptRequest(BaseModel):
    """Request to apply the best prompt to a profile."""

    profile_id: str = Field(..., description="Target LLM Profile ID")


# --- Dataclass Internal State Models ---


@dataclass
class BacktestCaseResult:
    """Result of a single backtest test case within a tuning round."""

    test_case: Dict[str, Any] = field(default_factory=dict)
    status: str = "pending"  # pending / running / completed / failed
    metrics: Dict[str, float] = field(default_factory=dict)
    total_return: float = 0.0
    buy_and_hold_return: float = 0.0
    excess_return: float = 0.0
    max_drawdown: float = 0.0
    composite_score: float = 0.0
    step_records: List[Dict[str, Any]] = field(default_factory=list)
    step_io_index: Dict[str, Any] = field(default_factory=dict)
    detailed_metrics: Dict[str, Any] = field(default_factory=dict)
    prompt_snapshot: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self, include_details: bool = True) -> dict:
        payload = {
            "test_case": self.test_case,
            "status": self.status,
            "metrics": self.metrics,
            "total_return": self.total_return,
            "buy_and_hold_return": self.buy_and_hold_return,
            "excess_return": self.excess_return,
            "max_drawdown": self.max_drawdown,
            "composite_score": self.composite_score,
            "detailed_metrics": self.detailed_metrics,
            "error": self.error,
        }
        if include_details:
            payload["step_records"] = self.step_records
            payload["step_io_index"] = self.step_io_index
            payload["prompt_snapshot"] = self.prompt_snapshot
        else:
            payload["step_records"] = []
            payload["step_io_index"] = {}
            payload["prompt_snapshot"] = {}
        return payload

    @classmethod
    def from_dict(cls, data: dict) -> "BacktestCaseResult":
        return cls(
            test_case=data.get("test_case", {}),
            status=data.get("status", "pending"),
            metrics=data.get("metrics", {}),
            total_return=data.get("total_return", 0.0),
            buy_and_hold_return=data.get("buy_and_hold_return", 0.0),
            excess_return=data.get("excess_return", 0.0),
            max_drawdown=data.get("max_drawdown", 0.0),
            composite_score=data.get("composite_score", 0.0),
            step_records=data.get("step_records", []),
            step_io_index=data.get("step_io_index", {}),
            detailed_metrics=data.get("detailed_metrics", {}),
            prompt_snapshot=data.get("prompt_snapshot", {}),
            error=data.get("error"),
        )


@dataclass
class TuningRound:
    """State for a single tuning round."""

    round_number: int = 0
    system_prompt: str = ""
    backtest_results: List[BacktestCaseResult] = field(default_factory=list)
    avg_composite_score: float = 0.0
    avg_excess_return: float = 0.0
    avg_absolute_return: float = 0.0
    avg_max_drawdown: float = 0.0
    baseline_source: str = "fresh_backtest"  # fresh_backtest / reused
    baseline_prompt_hash: str = ""
    judge_analysis: str = ""
    judge_suggested_prompt: str = ""
    judge_case_analyses: List[Dict[str, Any]] = field(default_factory=list)
    judge_tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    judge_final_tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    judge_tool_timeline: List[Dict[str, Any]] = field(default_factory=list)
    judge_strategy_baseline: Dict[str, float] = field(default_factory=dict)
    judge_strategy_results: List[Dict[str, Any]] = field(default_factory=list)
    judge_strategy_winner: Dict[str, Any] = field(default_factory=dict)
    judge_strategy_top2: List[Dict[str, Any]] = field(default_factory=list)
    candidate_pool_size: int = 0
    judge_debug: Dict[str, Any] = field(default_factory=dict)
    rollback_performed: bool = False
    round_comparison_snapshot: Dict[str, Any] = field(default_factory=dict)
    status: str = (
        "pending"  # pending / running_backtests / judging / completed / failed
    )

    def to_dict(self, include_details: bool = True) -> dict:
        return {
            "round_number": self.round_number,
            "system_prompt": self.system_prompt,
            "backtest_results": [
                r.to_dict(include_details=include_details)
                for r in self.backtest_results
            ],
            "avg_composite_score": self.avg_composite_score,
            "avg_excess_return": self.avg_excess_return,
            "avg_absolute_return": self.avg_absolute_return,
            "avg_max_drawdown": self.avg_max_drawdown,
            "baseline_source": self.baseline_source,
            "baseline_prompt_hash": self.baseline_prompt_hash,
            "judge_analysis": self.judge_analysis,
            "judge_suggested_prompt": self.judge_suggested_prompt,
            "judge_case_analyses": self.judge_case_analyses,
            "judge_tool_calls": self.judge_tool_calls,
            "judge_final_tool_calls": self.judge_final_tool_calls,
            "judge_tool_timeline": self.judge_tool_timeline,
            "judge_strategy_baseline": self.judge_strategy_baseline,
            "judge_strategy_results": self.judge_strategy_results,
            "judge_strategy_winner": self.judge_strategy_winner,
            "judge_strategy_top2": self.judge_strategy_top2,
            "candidate_pool_size": self.candidate_pool_size,
            "judge_debug": self.judge_debug,
            "rollback_performed": self.rollback_performed,
            "round_comparison_snapshot": self.round_comparison_snapshot,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TuningRound":
        return cls(
            round_number=data.get("round_number", 0),
            system_prompt=data.get("system_prompt", ""),
            backtest_results=[
                BacktestCaseResult.from_dict(r)
                for r in data.get("backtest_results", [])
            ],
            avg_composite_score=data.get("avg_composite_score", 0.0),
            avg_excess_return=data.get("avg_excess_return", 0.0),
            avg_absolute_return=data.get("avg_absolute_return", 0.0),
            avg_max_drawdown=data.get("avg_max_drawdown", 0.0),
            baseline_source=data.get("baseline_source", "fresh_backtest"),
            baseline_prompt_hash=data.get("baseline_prompt_hash", ""),
            judge_analysis=data.get("judge_analysis", ""),
            judge_suggested_prompt=data.get("judge_suggested_prompt", ""),
            judge_case_analyses=data.get("judge_case_analyses", []),
            judge_tool_calls=data.get("judge_tool_calls", []),
            judge_final_tool_calls=data.get("judge_final_tool_calls", []),
            judge_tool_timeline=data.get("judge_tool_timeline", []),
            judge_strategy_baseline=data.get("judge_strategy_baseline", {}),
            judge_strategy_results=data.get("judge_strategy_results", []),
            judge_strategy_winner=data.get("judge_strategy_winner", {}),
            judge_strategy_top2=data.get("judge_strategy_top2", []),
            candidate_pool_size=data.get("candidate_pool_size", 0),
            judge_debug=data.get("judge_debug", {}),
            rollback_performed=data.get("rollback_performed", False),
            round_comparison_snapshot=data.get("round_comparison_snapshot", {}),
            status=data.get("status", "pending"),
        )


@dataclass
class TuningSession:
    """Full state for a prompt tuning session."""

    session_id: str = ""
    status: str = "pending"  # pending / running / completed / cancelled / failed
    config: Dict[str, Any] = field(default_factory=dict)
    rounds: List[TuningRound] = field(default_factory=list)
    current_round: int = 0
    best_round: int = -1
    best_score: float = float("-inf")
    best_prompt: str = ""
    initial_prompt: str = ""
    progress_detail: str = ""
    overall_progress_percent: float = 0.0
    error_message: str = ""
    created_at: str = ""
    updated_at: str = ""
    last_heartbeat: str = ""  # Last heartbeat timestamp for detecting zombie sessions
    process_type: str = "subprocess"  # "subprocess" or "task"
    pid: Optional[int] = None
    cancel_requested: bool = False
    consecutive_decline_count: int = 0
    no_improve_streak: int = 0
    carryover_seeds: List[Dict[str, Any]] = field(default_factory=list)
    early_stop_reason: str = ""

    def to_dict(self, view: str = "full") -> dict:
        include_details = view != "compact"
        return {
            "session_id": self.session_id,
            "status": self.status,
            "config": self.config,
            "rounds": [r.to_dict(include_details=include_details) for r in self.rounds],
            "current_round": self.current_round,
            "best_round": self.best_round,
            "best_score": None if self.best_score == float("-inf") else self.best_score,
            "best_prompt": self.best_prompt,
            "initial_prompt": self.initial_prompt,
            "progress_detail": self.progress_detail,
            "overall_progress_percent": self.overall_progress_percent,
            "error_message": self.error_message,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_heartbeat": self.last_heartbeat,
            "process_type": self.process_type,
            "pid": self.pid,
            "cancel_requested": self.cancel_requested,
            "consecutive_decline_count": self.consecutive_decline_count,
            "no_improve_streak": self.no_improve_streak,
            "carryover_seeds": self.carryover_seeds,
            "early_stop_reason": self.early_stop_reason,
            "view": view,
        }

    def to_compact_dict(self) -> dict:
        """Compact view without heavy step-level details."""
        return self.to_dict(view="compact")

    @classmethod
    def from_dict(cls, data: dict) -> "TuningSession":
        # Handle best_score: None means -inf (no score yet)
        best_score = data.get("best_score")
        if best_score is None:
            best_score = float("-inf")

        return cls(
            session_id=data.get("session_id", ""),
            status=data.get("status", "pending"),
            config=data.get("config", {}),
            rounds=[TuningRound.from_dict(r) for r in data.get("rounds", [])],
            current_round=data.get("current_round", 0),
            best_round=data.get("best_round", -1),
            best_score=best_score,
            best_prompt=data.get("best_prompt", ""),
            initial_prompt=data.get("initial_prompt", ""),
            progress_detail=data.get("progress_detail", ""),
            overall_progress_percent=data.get("overall_progress_percent", 0.0),
            error_message=data.get("error_message", ""),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            last_heartbeat=data.get("last_heartbeat", ""),
            process_type=data.get("process_type", "subprocess"),
            pid=data.get("pid"),
            cancel_requested=bool(data.get("cancel_requested", False)),
            consecutive_decline_count=data.get("consecutive_decline_count", 0),
            no_improve_streak=data.get("no_improve_streak", 0),
            carryover_seeds=data.get("carryover_seeds", []),
            early_stop_reason=data.get("early_stop_reason", ""),
        )

    def to_summary_dict(self) -> dict:
        """Compact summary for list endpoints."""
        return {
            "session_id": self.session_id,
            "status": self.status,
            "current_round": self.current_round,
            "total_rounds": self.config.get("max_rounds", 0),
            "best_round": self.best_round,
            "best_score": None if self.best_score == float("-inf") else self.best_score,
            "overall_progress_percent": self.overall_progress_percent,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_heartbeat": self.last_heartbeat,
            "test_cases_count": len(self.config.get("test_cases", [])),
            "process_type": self.process_type,
            "pid": self.pid,
            "consecutive_decline_count": self.consecutive_decline_count,
            "no_improve_streak": self.no_improve_streak,
            "early_stop_reason": self.early_stop_reason,
        }
