"""
Portfolio API Routes

组合交易 API 端点

集成会话管理和 SSE 实时通信支持。
"""

import os
import sys
import traceback
import json
import asyncio
import math
from typing import List, Dict, Optional
from datetime import datetime
from fastapi import APIRouter, HTTPException, BackgroundTasks, Request, Query
from pydantic import BaseModel, ConfigDict, Field, field_validator
import numpy as np
import torch

# Add parent directory to path for imports
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from core.config import SystemConfig
from portfolio.env_portfolio import PortfolioEnv
from portfolio.networks import PortfolioActorCritic
from portfolio.train_portfolio import PortfolioTrainer
from portfolio.trainer import get_portfolio_training_manager, PortfolioTrainingSession
from portfolio.gateway import get_portfolio_gateway


router = APIRouter(tags=["portfolio"])


def safe_json(obj):
    """安全序列化：处理 NaN, inf, -inf 值"""
    import math

    if isinstance(obj, float):
        if math.isinf(obj) or math.isnan(obj):
            return None
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return [safe_json(item) for item in obj.tolist()]
    elif isinstance(obj, np.floating):
        return float(obj) if not (np.isinf(obj) or np.isnan(obj)) else None
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, dict):
        return {k: safe_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [safe_json(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(safe_json(item) for item in obj)
    return obj


def log_portfolio_error(endpoint: str, context: Dict, error: Exception) -> str:
    """记录 Portfolio API 错误并返回格式化日志"""
    error_msg = f"""
========================================
[Portfolio Error] {datetime.now().isoformat()}
Endpoint: {endpoint}
----------------------------------------
Context:
"""
    for key, value in context.items():
        error_msg += f"  {key}: {value}\n"
    error_msg += f"""----------------------------------------
Error Type: {type(error).__name__}
Error Message: {str(error)}
----------------------------------------
Traceback:
{traceback.format_exc()}
========================================
"""
    print(error_msg)
    return error_msg


# ============ Pydantic Models ============


class StockPoolItem(BaseModel):
    code: str
    dataset: str = "train"


class PortfolioTrainingRequest(BaseModel):
    stock_pool: List[StockPoolItem]
    # Portfolio settings: 0 = auto (min_stocks allows empty position, max_stocks = pool size)
    min_stocks: int = 0
    max_stocks: int = 0
    max_stocks_upper_bound: int = 64
    initial_cash: float = 100000.0
    num_episodes: int = 1000
    num_steps_per_episode: int = 1000  # 每个 episode 的 step 数量
    seed: Optional[int] = None
    execution_price_type: str = "next_open"
    use_curriculum: bool = True
    variable_context: bool = False
    weight_differential: float = 1.5
    weight_concentration: float = 3.0
    weight_uncertainty: float = 0.1
    uncertainty_threshold: float = 0.5

    @field_validator("execution_price_type")
    @classmethod
    def validate_execution_price_type(cls, v):
        if v not in {"next_open", "next_close"}:
            raise ValueError("execution_price_type must be next_open or next_close")
        return v


class PortfolioScoringRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    stock_codes: List[str]
    model_path: str
    seq_length: int = 10


class PortfolioRecommendationRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    stock_codes: List[str]
    model_path: str
    initial_cash: float = 100000.0
    risk_tolerance: str = "medium"  # low, medium, high


class PortfolioBacktestRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    stock_pool: List[StockPoolItem]
    model_path: str
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    initial_cash: float = 100000.0
    execution_price_type: str = "next_open"

    @field_validator("execution_price_type")
    @classmethod
    def validate_execution_price_type(cls, v):
        if v not in {"next_open", "next_close"}:
            raise ValueError("execution_price_type must be next_open or next_close")
        return v


class TrainingStatusResponse(BaseModel):
    session_id: str
    status: str  # running, completed, failed
    episode: int
    total_episodes: int
    current_reward: float
    best_reward: float
    curriculum_phase: str
    portfolio_value: float = 0
    portfolio_return: float = 0
    cash_ratio: float = 0
    message: Optional[str] = None

    @field_validator("current_reward", "best_reward")
    @classmethod
    def validate_reward(cls, v):
        """处理奖励值中的特殊值"""
        import math

        if isinstance(v, float) and (math.isinf(v) or math.isnan(v)):
            return None
        return v


class PortfolioScoreResponse(BaseModel):
    stock_code: str
    return_prob: float
    uncertainty: float
    composite_score: float
    rank: int
    interpretation: str = ""
    action_suggestion: str = ""
    risk_level: str = "medium"
    risk_note: str = ""


class PortfolioRecommendationResponse(BaseModel):
    stock_codes: List[str]
    target_weights: Dict[str, float]
    cash_weight: float
    confidence: float
    reasoning: str
    detailed_reasoning: str = ""


# ============ API Endpoints ============


@router.post("/training/start", response_model=TrainingStatusResponse)
async def start_portfolio_training(request: PortfolioTrainingRequest):
    """
    启动组合训练（使用会话管理器，支持 WebSocket 实时进度）
    """
    print(f"[Portfolio] 收到训练请求")

    try:
        # Validate stock pool is not empty
        if not request.stock_pool:
            raise HTTPException(status_code=400, detail="股票池不能为空，请先添加股票")

        print(f"[Portfolio] 股票池: {[item.code for item in request.stock_pool]}")

        # Build config
        config = SystemConfig()
        # Portfolio 始终使用 raw 数据
        config.portfolio.stock_pool = [
            (item.code, "raw") for item in request.stock_pool
        ]

        # Auto-calculate max_stocks from pool size if 0 or None
        pool_size = len(config.portfolio.stock_pool)
        if pool_size == 0:
            raise HTTPException(status_code=400, detail="股票池不能为空，请先添加股票")

        # Full-universe portfolio policy: each step decides over the full stock pool.
        config.portfolio.max_stocks = pool_size
        config.portfolio.max_stocks_upper_bound = max(
            request.max_stocks_upper_bound if request.max_stocks_upper_bound > 0 else 64,
            pool_size
        )
        config.portfolio.min_stocks = request.min_stocks
        config.portfolio.initial_cash = request.initial_cash
        config.portfolio.use_curriculum = request.use_curriculum
        config.portfolio.variable_context = request.variable_context
        config.portfolio.execution_price_type = request.execution_price_type
        config.portfolio.weight_differential = request.weight_differential
        config.portfolio.weight_concentration = request.weight_concentration
        config.portfolio.weight_uncertainty = request.weight_uncertainty
        config.portfolio.uncertainty_threshold = request.uncertainty_threshold

        # Validate environment by creating a test instance
        try:
            test_env = PortfolioEnv(config, allow_empty=True)
            if len(test_env.stock_codes) == 0:
                raise ValueError("股票池中没有可用的股票数据")
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

        # Get training manager
        manager = get_portfolio_training_manager()

        # Create session
        request_dict = {
            "num_episodes": request.num_episodes,
            "num_steps_per_episode": request.num_steps_per_episode,
            "seed": request.seed,
            "execution_price_type": request.execution_price_type,
            # Explicitly pass portfolio config parameters
            "initial_cash": request.initial_cash,
            "min_stocks": request.min_stocks,
            "max_stocks": config.portfolio.max_stocks,  # Use computed value
            "max_stocks_upper_bound": config.portfolio.max_stocks_upper_bound,
            "use_curriculum": request.use_curriculum,
            "variable_context": request.variable_context,
            "weight_differential": request.weight_differential,
            "weight_concentration": request.weight_concentration,
            "weight_uncertainty": request.weight_uncertainty,
            "uncertainty_threshold": request.uncertainty_threshold,
        }
        session_id = manager.create_session(config, request_dict)

        # Register with gateway for WebSocket
        gateway = get_portfolio_gateway()
        gateway.register_session(
            session_id,
            config={
                "stock_pool": [
                    (code, "raw") for code, _ in config.portfolio.stock_pool
                ],
                "min_stocks": config.portfolio.min_stocks,
                "max_stocks": config.portfolio.max_stocks,
                "max_stocks_upper_bound": config.portfolio.max_stocks_upper_bound,
                "initial_cash": config.portfolio.initial_cash,
                "execution_price_type": config.portfolio.execution_price_type,
                "use_curriculum": config.portfolio.use_curriculum,
                "weight_differential": config.portfolio.weight_differential,
                "weight_concentration": config.portfolio.weight_concentration,
                "weight_uncertainty": config.portfolio.weight_uncertainty,
                "uncertainty_threshold": config.portfolio.uncertainty_threshold,
            },
        )

        # Start the gateway watcher if not already running
        await gateway.start_watcher()

        # Start training
        if not manager.start_training(session_id):
            raise HTTPException(status_code=500, detail="训练启动失败")

        # Get initial status
        status = manager.get_session_status(session_id)

        # Convert field names to match TrainingStatusResponse
        status["session_id"] = status.pop("id")
        status["episode"] = status.pop("current_episode")

        # Publish init event to Event Bus for SSE
        try:
            from streaming.sse_endpoint import publish_sse_event, EventDomain, EventType
            publish_sse_event(
                session_id=session_id,
                event_type="started",
                payload={
                    "session_id": session_id,
                    "status": "started",
                    "config": {
                        "stock_pool": [item.code for item in request.stock_pool],
                        "num_episodes": request.num_episodes,
                        "initial_cash": request.initial_cash,
                    }
                },
                domain=EventDomain.PORTFOLIO.value
            )
        except Exception as e:
            print(f"[Portfolio] Warning: Failed to publish init event: {e}")

        # Add SSE URL to response
        status["sse_url"] = f"/api/portfolio/training/stream/{session_id}"
        status["websocket_url"] = f"/api/portfolio/ws/{session_id}"

        return TrainingStatusResponse(**status)

    except HTTPException:
        raise
    except Exception as e:
        log_portfolio_error(
            "/portfolio/training/start",
            {"stock_pool_count": len(request.stock_pool)},
            e,
        )
        raise HTTPException(status_code=500, detail=f"训练启动失败: {str(e)}")


@router.get("/training/{session_id}/status", response_model=TrainingStatusResponse)
async def get_training_status(session_id: str):
    """
    获取训练状态
    """
    manager = get_portfolio_training_manager()
    status = manager.get_session_status(session_id)

    if status is None:
        raise HTTPException(status_code=404, detail="Training session not found")

    # Convert field names to match TrainingStatusResponse
    status["session_id"] = status.pop("id")
    status["episode"] = status.pop("current_episode")

    return TrainingStatusResponse(**status)


@router.get("/training/sessions")
async def list_training_sessions(
    limit: int = Query(50, ge=1, le=500, description="Maximum number of sessions to return"),
):
    """
    列出所有训练会话
    """
    manager = get_portfolio_training_manager()
    sessions = await asyncio.to_thread(manager.list_sessions, limit)

    # Convert field names to match expected format
    converted_sessions = []
    for s in sessions:
        # Create a copy to avoid modifying the original
        s_copy = dict(s)
        s_copy["session_id"] = s_copy.pop("id")
        s_copy["episode"] = s_copy.pop("current_episode")

        converted_sessions.append(s_copy)

    return {"sessions": converted_sessions}


@router.post("/training/{session_id}/stop")
async def stop_training(session_id: str):
    """
    停止训练
    """
    manager = get_portfolio_training_manager()
    success = manager.stop_training(session_id)

    if not success:
        raise HTTPException(status_code=404, detail="Training session not found")

    # Update gateway status
    gateway = get_portfolio_gateway()
    session = gateway.get_session(session_id)
    if session:
        from portfolio.gateway import PortfolioGatewayStatus

        session.status = PortfolioGatewayStatus.CANCELLED

    return {"message": "Training stop requested"}


@router.post("/training/{session_id}/resume")
async def resume_training(session_id: str):
    """
    恢复已停止的训练
    """
    manager = get_portfolio_training_manager()
    success = manager.resume_training(session_id)

    if not success:
        raise HTTPException(
            status_code=404, detail="Training session not found or cannot resume"
        )

    # Get status and convert field names
    status = manager.get_session_status(session_id)
    if status:
        status["session_id"] = status.pop("id")
        status["episode"] = status.pop("current_episode")
        return TrainingStatusResponse(**status)

    return {"message": "Training resume requested", "session_id": session_id}


# Import required for SSE endpoint
from streaming.sse_endpoint import (
    create_sse_response,
    get_last_event_id_from_request,
    SSEConfig,
    EventDomain,
    EventType
)
from streaming.event_bus import get_event_bus


@router.get("/training/stream/{session_id}")
async def portfolio_training_stream(request: Request, session_id: str):
    """
    SSE endpoint for portfolio training real-time updates.

    Features:
    - Real-time progress updates (episode, metrics)
    - Event types: init, progress, completed, error
    - Last-Event-ID header for reconnection recovery
    - 15-second heartbeat
    - Automatic event replay on reconnection
    """
    # Get event bus
    event_bus = get_event_bus()

    # Get last event id for replay
    last_event_id = get_last_event_id_from_request(request)

    # Create event queue for external event injection
    event_queue = asyncio.Queue()

    # Register session for event queue if not already registered
    gateway = get_portfolio_gateway()
    gateway.register_event_queue(session_id, event_queue)

    # Return SSE response
    return create_sse_response(
        session_id=session_id,
        domain=EventDomain.PORTFOLIO.value,
        request=request,
        event_bus=event_bus,
        config=SSEConfig(),
        last_event_id=last_event_id,
        event_queue=event_queue
    )


@router.post("/score", response_model=List[PortfolioScoreResponse])
async def score_stocks(request: PortfolioScoringRequest):
    """
    批量打分

    返回每只股票的 return_prob, uncertainty, composite_score
    """
    raise HTTPException(
        status_code=410,
        detail="Stock scorer has been disabled to avoid non-date-bounded prediction leakage. Use the portfolio policy for T-close advice instead.",
    )


@router.post("/recommend", response_model=PortfolioRecommendationResponse)
async def get_recommendation(request: PortfolioRecommendationRequest):
    """
    获取组合推荐

    返回目标权重 + 调仓建议
    """
    raise HTTPException(
        status_code=410,
        detail="Scorer-based recommendation has been disabled. Generate advice from the trained portfolio policy with T-close observations.",
    )


@router.post("/backtest/start")
async def start_backtest(
    request: PortfolioBacktestRequest, background_tasks: BackgroundTasks
):
    """
    启动组合回测
    """
    session_id = f"backtest_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    try:
        # Build config
        config = SystemConfig()
        # Portfolio 始终使用 raw 数据
        config.portfolio.stock_pool = [
            (item.code, "raw") for item in request.stock_pool
        ]
        config.portfolio.initial_cash = request.initial_cash
        config.portfolio.execution_price_type = request.execution_price_type

        # Load model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Create environment
        try:
            env = PortfolioEnv(config)
        except ValueError as e:
            error_detail = f"""
========================================
[Portfolio Backtest Error] {datetime.now().isoformat()}
URL: POST /api/portfolio/backtest/start
Context:
  session_id: {session_id}
  stock_pool: {config.portfolio.stock_pool}
Error: {str(e)}
Traceback:
{traceback.format_exc()}
========================================
"""
            print(error_detail)
            error_msg = str(e)
            if "无法加载股票数据" in error_msg or "股票池为空" in error_msg:
                raise HTTPException(status_code=400, detail=error_msg)
            else:
                raise HTTPException(
                    status_code=400, detail=f"环境初始化失败: {error_msg}"
                )

        # Load policy
        state_dim = env._get_num_features() + 2  # 市场特征 + 2账户特征
        policy = PortfolioActorCritic(
            state_dim=state_dim,
            max_stocks=config.portfolio.max_stocks,
            hidden_dim=config.model.hidden_dim,
        ).to(device)

        if os.path.exists(request.model_path):
            if not policy.load_checkpoint(request.model_path, strict=False):
                raise HTTPException(
                    status_code=400,
                    detail=f"Model checkpoint could not be loaded: {request.model_path}",
                )
        else:
            raise HTTPException(
                status_code=404, detail=f"Model not found: {request.model_path}"
            )

        policy.eval()

        # Run backtest
        results = {
            "session_id": session_id,
            "status": "running",
            "trades": [],
            "daily_values": [],
            "final_value": 0.0,
            "total_return": 0.0,
        }

        def backtest_worker():
            try:
                state, info = env.reset()
                done = False
                step = 0

                while not done:
                    # Get action
                    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                    with torch.no_grad():
                        weight_logits, _, _, _ = policy(state_tensor)
                        weights = torch.softmax(weight_logits, dim=-1)

                    action = weights.cpu().numpy()[0]

                    # Step
                    next_state, reward, terminated, truncated, info = env.step(action)

                    # Record
                    results["daily_values"].append(
                        {
                            "step": step,
                            "total_value": info["total_value"],
                            "cash": info["cash"],
                            "portfolio_return": info["portfolio_return"],
                            "benchmark_return": info["benchmark_return"],
                        }
                    )

                    results["trades"].append(
                        {
                            "step": step,
                            "weights": info["weights"],
                            "turnover": info["turnover"],
                            "transaction_cost": info["transaction_cost"],
                        }
                    )

                    done = terminated or truncated
                    state = next_state
                    step += 1

                results["final_value"] = info["total_value"]
                results["total_return"] = info.get("portfolio_return", 0)
                results["status"] = "completed"

            except Exception as e:
                results["status"] = "failed"
                results["error"] = str(e)
                log_portfolio_error(
                    "/portfolio/backtest/start",
                    {"session_id": session_id, "step": step},
                    e,
                )

        # Run in background
        background_tasks.add_task(backtest_worker)

        return {"session_id": session_id, "status": "started"}

    except HTTPException:
        raise
    except Exception as e:
        log_portfolio_error(
            "/portfolio/backtest/start",
            {"stock_pool_count": len(request.stock_pool)},
            e,
        )
        raise HTTPException(status_code=500, detail=f"回测启动失败: {str(e)}")


def _sample_history_points(entries: list, max_points: Optional[int]) -> list:
    """Return at most max_points entries while preserving recent trend shape."""
    if max_points is None or max_points <= 0 or len(entries) <= max_points:
        return entries

    stride = max(1, math.ceil(len(entries) / max_points))
    sampled = entries[::stride]
    if sampled and sampled[-1] is not entries[-1]:
        sampled.append(entries[-1])
    return sampled[-max_points:]


@router.get("/training/{session_id}/metrics")
async def get_training_metrics(
    session_id: str,
    limit: Optional[int] = Query(
        None,
        ge=1,
        le=100000,
        description="Return only the latest N history rows before optional sampling.",
    ),
    max_points: Optional[int] = Query(
        None,
        ge=1,
        le=20000,
        description="Downsample returned history rows to at most this many points.",
    ),
    include_details: bool = Query(
        True,
        description="Check detail file existence and fill has_details for returned episodes.",
    ),
):
    """
    获取训练指标历史（包含 episode_history 和 metrics_history）
    """
    from portfolio.state_io import (
        load_state, get_state_dir,
        read_metrics_jsonl, STATE_DIR as PORT_STATE_DIR,
    )
    from pathlib import Path

    # Read metrics from JSONL sidecars and metadata from main file
    def _load_metrics():
        metrics = read_metrics_jsonl(
            PORT_STATE_DIR, session_id, "metrics_history", limit=limit
        )
        episodes = read_metrics_jsonl(
            PORT_STATE_DIR, session_id, "episode_history", limit=limit
        )
        return {
            "metrics_history": _sample_history_points(metrics, max_points),
            "episode_history": _sample_history_points(episodes, max_points),
        }

    sidecar_metrics = await asyncio.to_thread(_load_metrics)
    state = await asyncio.to_thread(load_state, session_id, include_metrics=False)

    if state is None:
        raise HTTPException(status_code=404, detail="Session not found")

    metrics_history = sidecar_metrics["metrics_history"]
    episode_history = sidecar_metrics["episode_history"]

    # 动态检查详情文件是否存在，更新has_details标志；只检查已返回的抽样窗口。
    if include_details:
        details_dir = get_state_dir() / "details" / session_id
        for ep in episode_history:
            if "has_details" not in ep or ep["has_details"] is None:
                episode_num = ep.get("episode", 0)
                detail_file = details_dir / f"ep_{episode_num}.json"
                ep["has_details"] = detail_file.exists()

    return {
        "session_id": session_id,
        "metrics_count": len(metrics_history),
        "metrics": metrics_history,
        "episode_history": episode_history,
        "episode_count": len(episode_history),
        "history_limit": limit,
        "history_max_points": max_points,
        "history_truncated": bool(limit or max_points),
        "current_episode": state.get("episode", 0),
        "total_episodes": state.get("total_episodes", 0),
        "best_reward": state.get("best_reward", 0),
        "curriculum_phase": state.get("curriculum_phase", "A"),
        "portfolio_value": state.get("portfolio_value", 0),
        "portfolio_return": state.get("portfolio_return", 0),
        "cash_ratio": state.get("cash_ratio", 0),
    }


@router.get("/training/{session_id}/detail")
async def get_session_detail(session_id: str):
    """
    获取会话完整详情（包含配置和完整状态）
    """
    from portfolio.state_io import get_state_file, load_state

    state_file = get_state_file(session_id)

    if not state_file.exists():
        raise HTTPException(status_code=404, detail="Session not found")

    state = load_state(session_id, include_metrics=True)
    if state is None:
        raise HTTPException(
            status_code=503,
            detail="Session state is being updated. Please retry shortly.",
        )

    return state


@router.get("/training/{session_id}/episode/{episode_num}")
async def get_episode_detail(session_id: str, episode_num: int):
    """
    获取指定 episode 的详细轨迹数据

    包含：states, actions, reward_vectors 等完整信息
    """
    from portfolio.state_io import get_state_dir, load_state
    from pathlib import Path

    detail_path = get_state_dir() / "details" / session_id / f"ep_{episode_num}.json"

    if not detail_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Episode {episode_num} details not found for session {session_id}",
        )

    try:
        with open(detail_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        steps = data.get("steps") if isinstance(data, dict) else None
        if isinstance(steps, list) and steps and not any(step.get("date") for step in steps if isinstance(step, dict)):
            # Older detail files did not persist dates. For episodes that reached
            # the dataset end before the max step cap, reconstruct the value date
            # from the aligned raw-date index. Full-length capped episodes cannot
            # be inferred safely, so the frontend will fall back to Step.
            try:
                state = load_state(session_id, include_metrics=False) or {}
                cfg = state.get("config", {}) or {}
                max_steps = int(cfg.get("num_steps_per_episode") or 0)
                if max_steps and len(steps) < max_steps:
                    stock_pool = cfg.get("stock_pool") or []
                    codes = []
                    for item in stock_pool:
                        if isinstance(item, dict) and item.get("code"):
                            codes.append(str(item.get("code")))
                        elif isinstance(item, (list, tuple)) and item:
                            codes.append(str(item[0]))
                        elif isinstance(item, str):
                            codes.append(item)
                    if codes:
                        from core.config import default_config
                        from core.data_manager import DataManager

                        backend_root = Path(__file__).resolve().parents[2]
                        stock_data_path = Path(default_config.paths.stock_data_path)
                        if not stock_data_path.is_absolute():
                            stock_data_path = backend_root / stock_data_path
                        manager = DataManager(str(stock_data_path))
                        manager.preload([(code, "raw") for code in codes], seq_length=10)
                        aligned_dates = manager.get_aligned_dates(codes, dataset_type="raw")
                        if len(aligned_dates) >= len(steps):
                            start_idx = len(aligned_dates) - len(steps)
                            for idx, step in enumerate(steps):
                                if isinstance(step, dict):
                                    date = str(aligned_dates[start_idx + idx])
                                    step["date"] = date
                                    step["value_date"] = date
            except Exception as enrich_error:
                print(f"[Portfolio] Warning: failed to enrich dates for {session_id} ep {episode_num}: {enrich_error}")
        if isinstance(steps, list) and steps and not any(
            isinstance(step, dict) and step.get("benchmark_value")
            for step in steps
        ):
            # Older detail files did not persist the equal-weight B&H baseline.
            # If dates are available, reconstruct a close-to-close equal-weight
            # series for visualization instead of leaving the comparison blank.
            try:
                state = load_state(session_id, include_metrics=False) or {}
                cfg = state.get("config", {}) or {}
                stock_pool = cfg.get("stock_pool") or []
                codes = []
                for item in stock_pool:
                    if isinstance(item, dict) and item.get("code"):
                        codes.append(str(item.get("code")))
                    elif isinstance(item, (list, tuple)) and item:
                        codes.append(str(item[0]))
                    elif isinstance(item, str):
                        codes.append(item)
                if codes and all(isinstance(step, dict) and step.get("date") for step in steps):
                    from core.config import default_config
                    from core.data_manager import DataManager

                    backend_root = Path(__file__).resolve().parents[2]
                    stock_data_path = Path(default_config.paths.stock_data_path)
                    if not stock_data_path.is_absolute():
                        stock_data_path = backend_root / stock_data_path
                    manager = DataManager(str(stock_data_path))
                    manager.preload([(code, "raw") for code in codes], seq_length=10)

                    price_by_code = {}
                    for code in codes:
                        cache = manager.get_stock_data(code, "raw")
                        close_col = "close" if "close" in cache.df.columns else "收盘" if "收盘" in cache.df.columns else None
                        if not close_col:
                            continue
                        date_to_idx = {str(date): idx for idx, date in enumerate(cache.dates)}
                        price_by_code[code] = {
                            date: float(cache.df.iloc[idx][close_col]) + float(cache.price_offset or 0.0)
                            for date, idx in date_to_idx.items()
                        }

                    first_date = str(steps[0].get("date"))
                    valid_base_prices = {
                        code: prices.get(first_date)
                        for code, prices in price_by_code.items()
                        if prices.get(first_date) and prices.get(first_date) > 0
                    }
                    initial_value = float(
                        cfg.get("initial_cash")
                        or data.get("initial_cash")
                        or steps[0].get("portfolio_value")
                        or 100000.0
                    )
                    if valid_base_prices and initial_value > 0:
                        shares = {
                            code: (initial_value / len(valid_base_prices)) / price
                            for code, price in valid_base_prices.items()
                        }
                        prev_benchmark_value = initial_value
                        for idx, step in enumerate(steps):
                            date = str(step.get("date"))
                            benchmark_value = sum(
                                share * float(price_by_code.get(code, {}).get(date, 0.0) or 0.0)
                                for code, share in shares.items()
                            )
                            if benchmark_value <= 0:
                                continue
                            benchmark_return = (
                                (benchmark_value - prev_benchmark_value) / prev_benchmark_value
                                if prev_benchmark_value > 0 and idx > 0 else 0.0
                            )
                            portfolio_value = float(step.get("portfolio_value") or 0.0)
                            prev_portfolio_value = float(steps[idx - 1].get("portfolio_value") or 0.0) if idx > 0 else portfolio_value
                            portfolio_return = (
                                (portfolio_value - prev_portfolio_value) / prev_portfolio_value
                                if prev_portfolio_value > 0 and idx > 0 else 0.0
                            )
                            step["benchmark_value"] = benchmark_value
                            step["benchmark_return"] = benchmark_return
                            step["excess_return"] = portfolio_return - benchmark_return
                            step["benchmark_estimated"] = True
                            prev_benchmark_value = benchmark_value
            except Exception as benchmark_error:
                print(f"[Portfolio] Warning: failed to enrich benchmark for {session_id} ep {episode_num}: {benchmark_error}")
        return data
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to load episode details: {str(e)}"
        )


@router.delete("/sessions/failed")
async def delete_failed_sessions():
    """
    一键删除所有非正常状态的训练会话（包括 failed, cancelled, stopped, stale）

    注意：保留 completed（已完成）会话作为历史记录，不删除 running/pending（运行中）会话。

    返回删除的会话数量和详情
    """
    from portfolio.state_io import get_state_dir, get_stop_signal_file, load_state, delete_state
    import shutil

    manager = get_portfolio_training_manager()
    state_dir = get_state_dir()

    # 获取所有会话
    sessions = manager.list_sessions()

    # 可删除的异常状态（不包括 completed）
    deletable_statuses = {"failed", "cancelled", "stopped", "stale"}

    # 筛选异常状态的会话
    deletable_sessions = [
        s for s in sessions
        if s.get("status") in deletable_statuses
    ]

    print(f"[DEBUG] Total sessions: {len(sessions)}, Deletable: {len(deletable_sessions)}")
    for s in deletable_sessions[:5]:
        print(f"[DEBUG] Deletable session: id={s.get('id')}, status={s.get('status')}")

    # 同时检查磁盘上的孤儿文件（不在内存中但有状态文件）
    orphan_sessions = []
    if state_dir.exists():
        for json_file in state_dir.glob("*.json"):
            # 跳过目录
            if json_file.is_dir():
                continue
            session_id = json_file.stem
            # 如果不在内存sessions中，检查是否为可删除的异常状态
            # Note: s.get('id') not 'session_id' because to_dict() uses 'id'
            session_ids_in_memory = {s.get('id') for s in sessions}
            if session_id not in session_ids_in_memory:
                try:
                    orphan_state = load_state(session_id)
                    if orphan_state and orphan_state.get("status") in deletable_statuses:
                        orphan_sessions.append(orphan_state)
                except Exception:
                    # 损坏的状态文件也可以删除
                    orphan_sessions.append({"session_id": session_id, "status": "unknown"})

    all_deletable = deletable_sessions + orphan_sessions

    if not all_deletable:
        return {
            "deleted_count": 0,
            "deleted_sessions": [],
            "message": "没有需要清理的异常会话"
        }

    deleted_sessions = []

    for session in all_deletable:
        session_id = session.get("session_id") or session.get("id")
        if not session_id:
            continue

        try:
            # 删除状态文件
            delete_state(session_id)

            # 删除相关文件
            state_file = state_dir / f"{session_id}.json"
            if state_file.exists():
                state_file.unlink()

            files_to_delete = [
                state_dir / f"{session_id}_checkpoint.pth",
                state_dir / f"{session_id}_best.pt",
                get_stop_signal_file(state_dir, session_id),
                state_dir / "logs" / f"{session_id}.log",
            ]

            for file_path in files_to_delete:
                if file_path.exists():
                    try:
                        file_path.unlink()
                    except Exception:
                        pass

            # 删除详情目录
            details_dir = state_dir / "details" / session_id
            if details_dir.exists() and details_dir.is_dir():
                try:
                    shutil.rmtree(details_dir)
                except Exception:
                    pass

            # 从 manager 中移除（如果存在）
            if session_id in manager.sessions:
                del manager.sessions[session_id]

            # 从 gateway 中注销
            gateway = get_portfolio_gateway()
            try:
                gateway.unregister_session(session_id)
            except Exception:
                pass

            deleted_sessions.append(session_id)

        except Exception as e:
            print(f"[Portfolio Delete Failed] Failed to delete session {session_id}: {e}")

    return {
        "deleted_count": len(deleted_sessions),
        "deleted_sessions": deleted_sessions,
        "message": f"已删除 {len(deleted_sessions)} 个异常会话（失败/取消/停止/僵尸）"
    }


@router.delete("/training/{session_id}")
async def delete_session(session_id: str):
    """
    删除训练会话及其状态文件

    支持删除：
    1. 终态会话（completed, cancelled, failed, stale）
    2. 损坏的会话（状态文件无法读取）
    3. 孤儿会话（状态文件存在但不在内存中）
    4. 僵尸会话（状态为 running 但进程已死亡）

    真正运行中的会话请先停止再删除。
    """
    from portfolio.state_io import get_state_dir, get_stop_signal_file, load_state, delete_state
    from portfolio.state_io import read_json_with_retry
    import shutil
    import time
    import platform
    import subprocess

    def is_process_alive(pid: int) -> bool:
        """Check if a process with given PID is still alive."""
        if pid is None or pid <= 0:
            return False
        try:
            system = platform.system()
            if system == "Windows":
                result = subprocess.run(
                    ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                    capture_output=True,
                    text=True,
                    timeout=2
                )
                return str(pid) in result.stdout
            else:
                import psutil
                return psutil.pid_exists(pid)
        except Exception:
            return False

    manager = get_portfolio_training_manager()
    state_dir = get_state_dir()
    state_file = state_dir / f"{session_id}.json"

    # 状态文件是否存在检查
    state_file_exists = state_file.exists()

    # 从内存获取会话状态
    session = manager.sessions.get(session_id)
    session_status = None
    pid = None

    if session:
        session_status = (
            session.status.value
            if hasattr(session.status, "value")
            else str(session.status)
        )
        pid = session.pid

    # 尝试从状态读取（优先数据库）
    state_data = None
    try:
        state_data = load_state(session_id)
    except Exception as e:
        # 状态读取失败时记录警告，但继续尝试删除
        print(
            f"[Portfolio Delete] Warning: Failed to load state for {session_id}: {e}"
        )

    # 如果 session 不在内存中，从 state_data 获取状态和 pid
    if not session and state_data:
        session_status = state_data.get("status")
        pid = state_data.get("pid")
        print(f"[Portfolio Delete] Loaded status from file: {session_status}, pid: {pid}")

    terminal_statuses = {"completed", "cancelled", "failed", "stopped", "stale"}

    # 状态不存在 -> 尝试删除孤儿文件
    if not state_data and not session:
        return {
            "status": "deleted",
            "files": [],
            "message": "Session state not found (may already be deleted)",
        }

    # 运行态保护：running/pending状态不允许直接删除，但要检测僵尸进程
    if session_status in {"running", "pending"}:
        # 检查进程是否真的活着
        actual_pid = pid or (state_data.get("pid") if state_data else None)
        if actual_pid and is_process_alive(actual_pid):
            # 进程真的在运行，拒绝删除
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "SESSION_RUNNING",
                    "message": "会话正在运行，请先停止训练再删除",
                    "session_id": session_id,
                    "status": session_status,
                    "pid": actual_pid,
                },
            )
        else:
            # 僵尸进程：状态显示running但进程已死，允许删除
            print(
                f"[Portfolio Delete] Detected zombie session {session_id}: "
                f"status={session_status}, pid={actual_pid} (dead)"
            )
            # 标记为僵尸会话，跳过后续的状态检查
            session_status = "stale"  # 修改状态为终态，允许删除

    # 非终态也不允许删除（但如果状态无法确定，则允许删除）
    if session_status and session_status not in terminal_statuses:
        raise HTTPException(
            status_code=400, detail=f"无法删除状态为 {session_status} 的会话"
        )

    # 状态无法确定时（文件损坏等），允许强制删除并记录
    if not session_status:
        print(
            f"[Portfolio Delete] Session status unclear for {session_id}, allowing force delete"
        )
        # 尝试停止可能的进程（如果有pid）
        if pid:
            try:
                manager.stop_training(session_id)
                time.sleep(0.3)
            except Exception as e:
                print(f"[Portfolio Delete] Failed to stop training: {e}")
    else:
        # 删除前先停止可能仍在运行的进程
        if pid:
            stopped = manager.stop_training(session_id)
            if stopped:
                print(f"[Portfolio Delete] Stopped training for session {session_id}")
            time.sleep(0.5)

    # 从数据库和文件删除状态
    delete_state(session_id)

    deleted_files = []

    # 删除文件（如果有）
    if state_file.exists():
        try:
            state_file.unlink()
            deleted_files.append(str(state_file))
        except Exception as e:
            print(f"[Portfolio Delete] Failed to delete state file: {e}")

    # 删除其他文件
    files_to_delete = [
        state_dir / f"{session_id}_checkpoint.pth",
        state_dir / f"{session_id}_best.pt",
        get_stop_signal_file(state_dir, session_id),
        state_dir / "logs" / f"{session_id}.log",
    ]

    for file_path in files_to_delete:
        if file_path.exists():
            try:
                file_path.unlink()
                deleted_files.append(str(file_path))
            except Exception as e:
                print(f"[Portfolio Delete] Failed to delete {file_path}: {e}")

    # Delete details directory
    details_dir = state_dir / "details" / session_id
    if details_dir.exists() and details_dir.is_dir():
        try:
            shutil.rmtree(details_dir)
            deleted_files.append(str(details_dir))
        except Exception as e:
            print(f"[Portfolio Delete] Failed to delete details directory: {e}")

    # Remove from manager's sessions dict
    if session_id in manager.sessions:
        del manager.sessions[session_id]

    # Unregister from gateway
    gateway = get_portfolio_gateway()
    try:
        gateway.unregister_session(session_id)
    except Exception as e:
        print(f"[Portfolio Delete] Failed to unregister from gateway: {e}")

    # Check if we actually deleted something
    # If session existed in memory, or we called delete_state, consider it a success
    # (delete_state might return False if nothing to delete, but that's OK)
    session_existed = session is not None or state_data is not None
    removed_from_manager = session_id in manager.sessions

    if removed_from_manager:
        # Already removed above, so delete was successful
        return {
            "status": "deleted",
            "files": deleted_files if deleted_files else [],
            "message": f"Session {session_id} deleted successfully"
        }
    elif session_existed:
        # Session existed but was not in manager (e.g., was cleaned up), still success
        return {
            "status": "deleted",
            "files": deleted_files if deleted_files else [],
            "message": f"Session {session_id} deleted successfully"
        }
    else:
        # Session never existed - return 404
        raise HTTPException(status_code=404, detail="Session not found")


@router.get("/models/list")
async def list_models(
    limit: int = Query(100, ge=1, le=1000, description="Maximum number of models to return"),
):
    """
    列出可用的组合模型
    """
    try:
        def _list_models():
            model_dir = "./model/portfolio"
            if not os.path.exists(model_dir):
                return {"models": []}

            models = []
            for root, dirs, files in os.walk(model_dir):
                for file in files:
                    if file.endswith(".pt") or file.endswith(".pth"):
                        path = os.path.join(root, file)
                        rel_path = os.path.relpath(path, model_dir)
                        stat = os.stat(path)
                        models.append(
                            {
                                "name": file,
                                "path": path,
                                "relative_path": rel_path,
                                "size": stat.st_size,
                                "modified_at": stat.st_mtime,
                            }
                        )

            models.sort(key=lambda item: item["modified_at"], reverse=True)
            return {"models": models[:limit]}

        return await asyncio.to_thread(_list_models)

    except Exception as e:
        log_portfolio_error(
            "/portfolio/models/list", {"model_dir": "./model/portfolio"}, e
        )
        raise HTTPException(status_code=500, detail=f"模型列表获取失败: {str(e)}")
