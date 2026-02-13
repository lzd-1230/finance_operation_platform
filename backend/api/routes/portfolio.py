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
from typing import List, Dict, Optional
from datetime import datetime
from fastapi import APIRouter, HTTPException, BackgroundTasks, WebSocket, WebSocketDisconnect, Request
from pydantic import BaseModel, Field, field_validator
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
from portfolio.stock_scorer import PortfolioStockScorer
from portfolio.trainer import get_portfolio_training_manager, PortfolioTrainingSession
from portfolio.gateway import get_portfolio_gateway


router = APIRouter(tags=["portfolio"])

# Global scorer cache
_scorer_instances: Dict[str, PortfolioStockScorer] = {}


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
    initial_cash: float = 1000000.0
    num_episodes: int = 1000
    pretrained_model_path: Optional[str] = None
    use_curriculum: bool = True
    variable_context: bool = False


class PortfolioScoringRequest(BaseModel):
    stock_codes: List[str]
    model_path: str
    seq_length: int = 10


class PortfolioRecommendationRequest(BaseModel):
    stock_codes: List[str]
    model_path: str
    initial_cash: float = 1000000.0
    risk_tolerance: str = "medium"  # low, medium, high


class PortfolioBacktestRequest(BaseModel):
    stock_pool: List[StockPoolItem]
    model_path: str
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    initial_cash: float = 1000000.0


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


class PortfolioRecommendationResponse(BaseModel):
    stock_codes: List[str]
    target_weights: Dict[str, float]
    cash_weight: float
    confidence: float
    reasoning: str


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

        config.portfolio.max_stocks = (
            request.max_stocks if request.max_stocks > 0 else pool_size
        )
        config.portfolio.min_stocks = request.min_stocks
        config.portfolio.initial_cash = request.initial_cash
        config.portfolio.use_curriculum = request.use_curriculum
        config.portfolio.variable_context = request.variable_context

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
            "pretrained_model_path": request.pretrained_model_path,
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
                "initial_cash": config.portfolio.initial_cash,
                "use_curriculum": config.portfolio.use_curriculum,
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
    from portfolio.state_io import load_state

    manager = get_portfolio_training_manager()
    status = manager.get_session_status(session_id)

    if status is None:
        raise HTTPException(status_code=404, detail="Training session not found")

    # Load episode_history from state file
    state = load_state(session_id)
    if state:
        status["episode_history"] = state.get("episode_history", [])

    # Convert field names to match TrainingStatusResponse
    status["session_id"] = status.pop("id")
    status["episode"] = status.pop("current_episode")

    return TrainingStatusResponse(**status)


@router.get("/training/sessions")
async def list_training_sessions():
    """
    列出所有训练会话
    """
    manager = get_portfolio_training_manager()
    sessions = manager.list_sessions()

    # Convert field names to match expected format
    converted_sessions = []
    for s in sessions:
        s["session_id"] = s.pop("id")
        s["episode"] = s.pop("current_episode")
        converted_sessions.append(s)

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


@router.websocket("/ws/{session_id}")
async def portfolio_training_websocket(websocket: WebSocket, session_id: str):
    """
    Portfolio training WebSocket endpoint for real-time progress updates.

    Messages:
    - progress: Training progress update
    - completed: Training completed
    - error: Error occurred
    """
    from fastapi import status

    await websocket.accept()
    gateway = get_portfolio_gateway()

    # Add WebSocket connection
    success = await gateway.add_websocket(session_id, websocket)
    if not success:
        await websocket.close(code=status.WS_1008_GOING_AWAY)
        return

    try:
        # Send initial status
        session = gateway.get_session(session_id)
        if session:
            await websocket.send_json(session.to_progress_dict())

        # Keep connection alive and handle incoming messages
        while True:
            # Receive client messages (e.g., ping)
            data = await websocket.receive_text()

            # Handle ping/pong for keep-alive
            if data == "ping":
                await websocket.send_json({"type": "pong"})

    except WebSocketDisconnect:
        print(f"[Portfolio WS] Client disconnected from session {session_id}")
    except Exception as e:
        print(f"[Portfolio WS] Error for session {session_id}: {e}")
    finally:
        await gateway.remove_websocket(session_id, websocket)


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
    try:
        # Create or get scorer
        cache_key = f"{request.model_path}_{request.seq_length}"
        if cache_key not in _scorer_instances:
            _scorer_instances[cache_key] = PortfolioStockScorer(
                model_path=request.model_path, seq_length=request.seq_length
            )

        scorer = _scorer_instances[cache_key]
        results = scorer.score_stocks(request.stock_codes)

        # Sort by composite score
        results.sort(key=lambda x: x["composite_score"], reverse=True)

        # Add rank
        for i, result in enumerate(results):
            result["rank"] = i + 1

        return [PortfolioScoreResponse(**r) for r in results]

    except HTTPException:
        raise
    except Exception as e:
        log_portfolio_error(
            "/portfolio/score",
            {"model_path": request.model_path, "stock_count": len(request.stock_codes)},
            e,
        )
        raise HTTPException(status_code=500, detail=f"打分失败: {str(e)}")


@router.post("/recommend", response_model=PortfolioRecommendationResponse)
async def get_recommendation(request: PortfolioRecommendationRequest):
    """
    获取组合推荐

    返回目标权重 + 调仓建议
    """
    try:
        # Create scorer
        scorer = PortfolioStockScorer(model_path=request.model_path, seq_length=10)

        # Get scores
        scores = scorer.score_stocks(request.stock_codes)

        # Calculate target weights based on scores and risk tolerance
        total_score = sum(s["composite_score"] for s in scores)

        if total_score <= 0:
            # Equal weight if all scores are negative
            n = len(request.stock_codes)
            weights = {s["stock_code"]: 1.0 / n for s in scores}
            cash_weight = 0.0
        else:
            # Weight proportional to score
            weights = {}
            for s in scores:
                weights[s["stock_code"]] = max(0, s["composite_score"]) / total_score

            # Cash buffer based on risk tolerance
            if request.risk_tolerance == "low":
                cash_weight = 0.3
            elif request.risk_tolerance == "high":
                cash_weight = 0.05
            else:  # medium
                cash_weight = 0.15

            # Normalize stock weights
            stock_weight_sum = sum(weights.values())
            if stock_weight_sum > 0:
                for code in weights:
                    weights[code] *= 1 - cash_weight

        # Build reasoning
        top_picks = sorted(scores, key=lambda x: x["composite_score"], reverse=True)[:3]
        reasoning = f"Top picks: {', '.join([s['stock_code'] for s in top_picks])}. "
        reasoning += f"Based on {request.risk_tolerance} risk tolerance with {cash_weight * 100:.0f}% cash buffer."

        # Calculate confidence (average of top 3 scores)
        confidence = (
            np.mean([s["composite_score"] for s in top_picks]) if top_picks else 0.5
        )

        return PortfolioRecommendationResponse(
            stock_codes=request.stock_codes,
            target_weights=weights,
            cash_weight=cash_weight,
            confidence=float(confidence),
            reasoning=reasoning,
        )

    except HTTPException:
        raise
    except Exception as e:
        log_portfolio_error(
            "/portfolio/recommend",
            {"model_path": request.model_path, "stock_count": len(request.stock_codes)},
            e,
        )
        raise HTTPException(status_code=500, detail=f"推荐生成失败: {str(e)}")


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
        state_dim = env._get_num_features() + 5  # Phase 2: +2账户 +3预测
        policy = PortfolioActorCritic(
            state_dim=state_dim,
            max_stocks=config.portfolio.max_stocks,
            hidden_dim=config.model.hidden_dim,
        ).to(device)

        if os.path.exists(request.model_path):
            checkpoint = torch.load(request.model_path, map_location=device)
            policy.load_state_dict(checkpoint["policy_state_dict"])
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


@router.get("/training/{session_id}/metrics")
async def get_training_metrics(session_id: str):
    """
    获取训练指标历史（包含 episode_history 和 metrics_history）
    """
    from portfolio.state_io import load_state

    state = load_state(session_id)

    if state is None:
        raise HTTPException(status_code=404, detail="Session not found")

    metrics_history = state.get("metrics_history", [])
    episode_history = state.get("episode_history", [])

    return {
        "session_id": session_id,
        "metrics_count": len(metrics_history),
        "metrics": metrics_history,
        "episode_history": episode_history,
        "episode_count": len(episode_history),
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

    state = load_state(session_id)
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
    from portfolio.state_io import get_state_dir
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
        return data
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to load episode details: {str(e)}"
        )


@router.delete("/training/{session_id}")
async def delete_session(session_id: str):
    """
    删除训练会话及其状态文件

    支持删除：
    1. 终态会话（completed, cancelled, failed, stale）
    2. 损坏的会话（状态文件无法读取）
    3. 孤儿会话（状态文件存在但不在内存中）

    运行中会话请先停止再删除。
    """
    from portfolio.state_io import get_state_dir, get_stop_signal_file, load_state
    from portfolio.state_io import read_json_with_retry
    import shutil
    import time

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

    # 尝试从状态文件读取状态（即使损坏也要获取pid）
    state_data = None
    if state_file_exists:
        try:
            state_data = load_state(session_id)
        except Exception as e:
            # 文件损坏时记录警告，但继续尝试删除
            print(
                f"[Portfolio Delete] Warning: Failed to load state file for {session_id}: {e}"
            )
            # 尝试直接读取原始内容获取pid
            try:
                raw_data = read_json_with_retry(
                    state_file, retries=2, delay_ms=20, context=f"delete_{session_id}"
                )
                if raw_data:
                    pid = raw_data.get("pid")
            except Exception as e2:
                print(f"[Portfolio Delete] Warning: Failed to read raw state: {e2}")

    terminal_statuses = {"completed", "cancelled", "failed", "stale"}

    # 状态文件不存在 -> 尝试删除孤儿文件
    if not state_file_exists and not session:
        return {
            "status": "deleted",
            "files": [],
            "message": "Session state file not found (may already be deleted)",
        }

    # 运行态保护：running/pending状态不允许直接删除
    if session_status in {"running", "pending"}:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "SESSION_RUNNING",
                "message": "会话正在运行，请先停止训练再删除",
                "session_id": session_id,
                "status": session_status,
            },
        )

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

    deleted_files = []
    max_retries = 5
    retry_delay = 0.1

    # 删除状态文件（即使损坏也要尝试）
    for attempt in range(max_retries):
        try:
            if state_file.exists():
                state_file.unlink()
                deleted_files.append(str(state_file))
            break
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
                continue
            print(
                f"[Portfolio Delete] Failed to delete state file after {max_retries} attempts: {e}"
            )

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

    if deleted_files:
        return {"status": "deleted", "files": deleted_files}
    else:
        raise HTTPException(status_code=404, detail="Session not found")


@router.get("/models/list")
async def list_models():
    """
    列出可用的组合模型
    """
    try:
        model_dir = "./model/portfolio"
        if not os.path.exists(model_dir):
            return {"models": []}

        models = []
        for root, dirs, files in os.walk(model_dir):
            for file in files:
                if file.endswith(".pt") or file.endswith(".pth"):
                    path = os.path.join(root, file)
                    rel_path = os.path.relpath(path, model_dir)
                    models.append(
                        {
                            "name": file,
                            "path": path,
                            "relative_path": rel_path,
                            "size": os.path.getsize(path),
                        }
                    )

        return {"models": models}

    except Exception as e:
        log_portfolio_error(
            "/portfolio/models/list", {"model_dir": "./model/portfolio"}, e
        )
        raise HTTPException(status_code=500, detail=f"模型列表获取失败: {str(e)}")
