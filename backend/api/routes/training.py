"""
Training management API routes.
"""

import os
import sys
import time
from copy import deepcopy
from typing import Optional, List, Dict, Any
from fastapi import APIRouter, HTTPException, Request, Query
from pydantic import BaseModel
import asyncio
import json
from pathlib import Path
import torch

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core.config import SystemConfig, TrainingConfig, ModelConfig, EnvConfig, RewardConfig
from training.trainer import (
    TrainingManager,
    get_training_manager,
    TrainingStatus,
    get_state_file,
    is_training_session_state_file,
    load_state_from_file,
    save_state_to_file,
    STATE_DIR as TRAINING_STATE_DIR,
)
from training.state_io import (
    read_metrics_jsonl,
    delete_metrics_sidecars,
    get_stop_signal_file,
)
from pydantic import Field
from datetime import datetime
import uuid

router = APIRouter()


def _request_to_explicit_dict(request: "TrainingRequest") -> Dict[str, Any]:
    """Extract explicitly provided request fields only (exclude defaults)."""
    if hasattr(request, "model_dump"):
        data = request.model_dump(exclude_unset=True, exclude_none=True)
    else:
        data = request.dict(exclude_unset=True, exclude_none=True)
    return data or {}


def _list_recent_session_summaries(limit: int) -> List[Dict[str, Any]]:
    """Read recent session metadata without instantiating the training manager."""
    if not TRAINING_STATE_DIR.exists():
        return []

    state_files = sorted(
        (
            path
            for path in TRAINING_STATE_DIR.glob("*.json")
            if is_training_session_state_file(path)
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )[:limit]

    sessions = []
    for state_file in state_files:
        session_id = state_file.stem
        state = load_state_from_file(session_id, include_metrics=False)
        if not state:
            continue
        sessions.append({
            "id": state.get("id") or session_id,
            "status": state.get("status", "pending"),
            "config": state.get("config"),
            "start_time": state.get("start_time"),
            "end_time": state.get("end_time"),
            "current_episode": state.get("current_episode", 0),
            "current_step": state.get("current_step", 0),
            "total_reward": state.get("total_reward", 0),
            "error_message": state.get("error_message"),
            "pid": state.get("pid"),
            "model_path": state.get("model_path"),
            "partial_weight_loaded": state.get("partial_weight_loaded", False),
            "mode": state.get("mode", "single"),
            "current_stage": state.get("current_stage", "stage2"),
            "stage1_completed": bool(state.get("stage1_completed", False)),
            "stage_switch_step": state.get("stage_switch_step"),
            "stage1_train_steps_done": int(state.get("stage1_train_steps_done", 0)),
            "stage1_round": int(state.get("stage1_round", 0)),
            "stage1_val_last_step": int(state.get("stage1_val_last_step", 0)),
        })

    return sessions


def _is_pid_alive(pid: Any) -> bool:
    """Best-effort process liveness check used for zombie session cleanup."""
    try:
        pid_int = int(pid or 0)
    except (TypeError, ValueError):
        return False
    if pid_int <= 0:
        return False
    try:
        os.kill(pid_int, 0)
        return True
    except (OSError, PermissionError):
        return False


def _is_deletable_abnormal_session(state: Optional[Dict[str, Any]]) -> bool:
    """Return true for failed/cancelled/stale sessions and dead running zombies."""
    if not state:
        return True

    status = str(state.get("status", "") or "").lower()
    if status in {"failed", "cancelled", "stopped", "stale"}:
        return True

    # Only treat running sessions as abnormal when they explicitly carry a dead PID.
    # Missing PID can happen for just-created sessions, so it is not deleted here.
    if status == "running" and state.get("pid") is not None:
        return not _is_pid_alive(state.get("pid"))

    return False


def _delete_session_files(session_id: str) -> List[str]:
    """Delete persisted files for a single-stock training session."""
    import shutil

    state_dir = TRAINING_STATE_DIR
    state_file = state_dir / f"{session_id}.json"
    checkpoint_file = state_dir / f"{session_id}_checkpoint.pth"
    best_file = state_dir / f"{session_id}_best.pt"
    stop_signal_file = get_stop_signal_file(state_dir, session_id)
    lock_file = state_dir / f"{session_id}.json.lock"
    log_file = state_dir / "logs" / f"{session_id}.log"

    deleted_files = []

    for file_path in (state_file, checkpoint_file, best_file, stop_signal_file, lock_file, log_file):
        if file_path.exists() and file_path.is_file():
            try:
                file_path.unlink()
                deleted_files.append(str(file_path))
            except Exception:
                pass

    deleted_files.extend(delete_metrics_sidecars(state_dir, session_id))

    details_dir = state_dir / "details" / session_id
    if details_dir.exists() and details_dir.is_dir():
        shutil.rmtree(details_dir)
        deleted_files.append(str(details_dir))

    return deleted_files


def _remove_session_from_runtime(session_id: str) -> None:
    """Best-effort runtime cleanup after deleting persisted state."""
    manager = get_training_manager()
    if session_id in manager.sessions:
        del manager.sessions[session_id]

    try:
        from training.gateway import get_training_gateway

        get_training_gateway().unregister_session(session_id)
    except Exception:
        pass


def _deep_merge_dict(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Deep-merge nested dicts, replacing non-dict leaves."""
    result = deepcopy(base) if isinstance(base, dict) else {}
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge_dict(result[key], value)
        else:
            result[key] = value
    return result


def _build_effective_resume_config(
    base_config: Dict[str, Any], explicit_overrides: Dict[str, Any]
) -> Dict[str, Any]:
    """Build effective resume config from saved config + explicit overrides."""
    effective = _deep_merge_dict(base_config or {}, explicit_overrides or {})

    # Normalize stock_configs shape for downstream train_process compatibility
    stock_cfgs = effective.get("stock_configs")
    if isinstance(stock_cfgs, list):
        normalized = []
        for item in stock_cfgs:
            if isinstance(item, dict):
                code = str(item.get("code", "")).strip()
                dataset = str(item.get("dataset", "raw") or "raw")
                if code:
                    normalized.append({"code": code, "dataset": dataset})
        effective["stock_configs"] = normalized
        if normalized and not effective.get("stock_code"):
            effective["stock_code"] = normalized[0]["code"]

    return effective


class StockDatasetConfig(BaseModel):
    """Single stock configuration with dataset type."""
    code: str
    dataset: str = "raw"  # "raw" or "train"


class TrainingRequest(BaseModel):
    """Training configuration request."""
    # Multi-stock configuration (new)
    stock_configs: List[StockDatasetConfig] = []

    # Environment config (stock_code kept for backward compatibility)
    stock_code: Optional[str] = "600019"
    seq_length: int = 10
    initial_balance: float = 100000
    initial_stock_owned: int = 0
    
    # Training config
    K_epochs: int = 20
    eps_clip: float = 0.2
    gamma: float = 0.99
    lr_actor: float = 0.0001
    lr_critic: float = 0.003
    update_num: int = 100
    episode_num: int = 1
    step_num: int = 6000
    
    # Model config - common
    architecture: str = "lstm_base"  # "lstm_base" or "itransformer"
    hidden_dim: int = 256
    dropout: float = 0.2
    
    # Model config - LSTM-Base specific
    residual_num_lstm: int = 5
    residual_num_fc: int = 5
    
    # Model config - iTransformer specific
    n_heads: int = 8
    d_ff: int = 512
    e_layers: int = 3
    
    # Advanced training options
    random_init: bool = True
    use_per: bool = False
    per_batch_size: int = 256
    resume_from: Optional[str] = None  # Path to model to resume training from

    # Reward configuration
    reward_mode: str = "default"  # "default" or "swing"
    default_alpha_benchmark_exposure: float = 0.5
    default_drawdown_weight: float = 0.4
    default_invalid_action_penalty: float = 0.005
    default_invalid_action_scale: float = 0.045
    default_invalid_action_cap: float = 0.05
    default_flat_noop_penalty_warmup: int = 3
    default_flat_noop_penalty_scale: float = 0.03
    default_flat_noop_penalty_cap: float = 1.5

    # PPO exploration schedule
    entropy_coef: float = 0.005
    entropy_coef_end: float = 0.01
    entropy_decay_steps: int = 500000

    # Large Buffer Mode parameters
    large_buffer_mode: bool = False
    buffer_size: int = 2048
    mini_batch_size: int = 64
    use_gae: bool = True
    gae_lambda: float = 0.95
    normalize_advantage: bool = True
    use_mhv: bool = False

    # Dual-Layer Reward Function parameters
    use_dual_layer: bool = False
    reward_lr: Optional[float] = 0.0001
    reward_buffer_size: int = 100
    reward_frequency: int = 1024
    reward_hidden_dim: Optional[int] = None
    reward_encode_dim: Optional[int] = None
    # Reward Transformer (sequence encoder) parameters
    reward_use_transformer: bool = True
    reward_transformer_heads: int = 4
    reward_transformer_layers: int = 1
    reward_transformer_dropout: float = 0.1
    reward_transformer_pooling: str = "mean"

    # Return Prediction configuration
    return_prediction: Optional[Dict[str, Any]] = None

    def to_system_config(self) -> SystemConfig:
        """Convert to SystemConfig object."""
        # Build stock_list from stock_configs or fall back to stock_code
        if self.stock_configs:
            stock_list = [(s.code, s.dataset) for s in self.stock_configs]
        elif self.stock_code:
            stock_list = [(self.stock_code, "raw")]
        else:
            stock_list = [("600019", "raw")]

        # Use first stock code for backward compatibility
        primary_code = stock_list[0][0] if stock_list else "600019"

        return SystemConfig(
            training=TrainingConfig(
                K_epochs=self.K_epochs,
                eps_clip=self.eps_clip,
                gamma=self.gamma,
                lr_actor=self.lr_actor,
                lr_critic=self.lr_critic,
                update_num=self.update_num,
                episode_num=self.episode_num,
                step_num=self.step_num,
                use_per=self.use_per,
                per_batch_size=self.per_batch_size,
                large_buffer_mode=self.large_buffer_mode,
                buffer_size=self.buffer_size,
                mini_batch_size=self.mini_batch_size,
                use_gae=self.use_gae,
                gae_lambda=self.gae_lambda,
                normalize_advantage=self.normalize_advantage,
                use_mhv=self.use_mhv,
                entropy_coef=self.entropy_coef,
                entropy_coef_end=self.entropy_coef_end,
                entropy_decay_steps=self.entropy_decay_steps,
            ),
            model=ModelConfig(
                architecture=self.architecture,
                hidden_dim=self.hidden_dim,
                dropout=self.dropout,
                residual_num_lstm=self.residual_num_lstm,
                residual_num_fc=self.residual_num_fc,
                n_heads=self.n_heads,
                d_ff=self.d_ff,
                e_layers=self.e_layers
            ),
            env=EnvConfig(
                stock_list=stock_list,  # Multi-stock support
                code=primary_code,  # Backward compatibility
                seq_length=self.seq_length,
                initial_balance=self.initial_balance,
                initial_stock_owned=self.initial_stock_owned,
                random_init=self.random_init
            ),
            reward=RewardConfig(
                reward_mode=self.reward_mode,
                default_alpha_benchmark_exposure=self.default_alpha_benchmark_exposure,
                default_drawdown_weight=self.default_drawdown_weight,
                default_invalid_action_penalty=self.default_invalid_action_penalty,
                default_invalid_action_scale=self.default_invalid_action_scale,
                default_invalid_action_cap=self.default_invalid_action_cap,
                default_flat_noop_penalty_warmup=self.default_flat_noop_penalty_warmup,
                default_flat_noop_penalty_scale=self.default_flat_noop_penalty_scale,
                default_flat_noop_penalty_cap=self.default_flat_noop_penalty_cap,
            ),
            train_mode=True
        )


class SessionInfo(BaseModel):
    id: str
    status: str
    start_time: Optional[str]
    end_time: Optional[str]
    current_episode: int
    current_step: int
    total_reward: float
    error_message: Optional[str]


class ModelProfileRequest(BaseModel):
    """Model profiling request for parameter count and inference latency."""

    architecture: str = Field(default="itransformer", pattern="^(lstm_base|itransformer)$")

    # Model hyperparameters (from model section)
    hidden_dim: int = Field(default=256, ge=1, le=8192)
    dropout: float = Field(default=0.2, ge=0.0, lt=1.0)
    residual_num_lstm: int = Field(default=5, ge=1, le=32)
    residual_num_fc: int = Field(default=5, ge=1, le=32)
    n_heads: int = Field(default=8, ge=1, le=64)
    d_ff: int = Field(default=512, ge=1, le=65536)
    e_layers: int = Field(default=3, ge=1, le=64)
    init_log_std: float = Field(default=-0.7, ge=-20.0, le=20.0)

    # Synthetic input shape used only for profiling
    seq_len: int = Field(default=60, ge=1, le=2048)
    feature_dim: int = Field(default=9, ge=1, le=4096)

    # Benchmark controls
    batch_size: int = Field(default=1, ge=1, le=1024)
    warmup_iters: int = Field(default=20, ge=0, le=5000)
    measure_iters: int = Field(default=100, ge=1, le=20000)
    device: str = Field(default="auto", pattern="^(auto|cpu|cuda)$")
    include_actor: bool = True
    include_critic: bool = True


def _build_model_config_from_profile(request: "ModelProfileRequest") -> ModelConfig:
    """Build model config used by PPO agent from profiling request."""
    architecture = str(request.architecture).strip().lower()
    if architecture not in ("lstm_base", "itransformer"):
        raise HTTPException(status_code=400, detail=f"Unsupported architecture: {architecture}")

    if architecture == "itransformer":
        if request.hidden_dim % request.n_heads != 0:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Invalid iTransformer params: hidden_dim ({request.hidden_dim}) "
                    f"must be divisible by n_heads ({request.n_heads})"
                ),
            )
        if request.d_ff < request.hidden_dim:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Invalid iTransformer params: d_ff ({request.d_ff}) "
                    f"must be >= hidden_dim ({request.hidden_dim})"
                ),
            )

    model_config = ModelConfig(
        architecture=architecture,
        hidden_dim=request.hidden_dim,
        dropout=request.dropout,
        residual_num_lstm=request.residual_num_lstm,
        residual_num_fc=request.residual_num_fc,
        n_heads=request.n_heads,
        d_ff=request.d_ff,
        e_layers=request.e_layers,
        init_log_std=request.init_log_std,
    )
    model_config.seq_len = request.seq_len
    return model_config


def _resolve_profile_device(device_request: str) -> torch.device:
    """Resolve profiling device with auto->CUDA fallback to CPU."""
    normalized = str(device_request or "auto").strip().lower()
    if normalized == "cpu":
        return torch.device("cpu")
    if normalized == "cuda":
        if not torch.cuda.is_available():
            raise HTTPException(
                status_code=400,
                detail="CUDA requested but not available on this machine",
            )
        return torch.device("cuda")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _percentile(values: List[float], quantile: float) -> float:
    """Compute percentile with linear interpolation."""
    if not values:
        return 0.0
    sorted_values = sorted(values)
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    quantile = max(0.0, min(1.0, float(quantile)))
    index = (len(sorted_values) - 1) * quantile
    lower = int(index)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = index - lower
    return float(sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight)


def _summarize_latency(latency_samples_ms: List[float]) -> Dict[str, float]:
    """Summarize latency samples in milliseconds."""
    if not latency_samples_ms:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": round(sum(latency_samples_ms) / len(latency_samples_ms), 4),
        "p50": round(_percentile(latency_samples_ms, 0.50), 4),
        "p95": round(_percentile(latency_samples_ms, 0.95), 4),
        "min": round(min(latency_samples_ms), 4),
        "max": round(max(latency_samples_ms), 4),
    }


def _profile_latency(forward_fn, warmup_iters: int, measure_iters: int, use_cuda_sync: bool) -> Dict[str, float]:
    """Benchmark one forward path and return latency summary."""
    with torch.no_grad():
        for _ in range(max(0, warmup_iters)):
            forward_fn()
        if use_cuda_sync:
            torch.cuda.synchronize()

        samples = []
        for _ in range(max(1, measure_iters)):
            start = time.perf_counter()
            forward_fn()
            if use_cuda_sync:
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            samples.append(elapsed_ms)
    return _summarize_latency(samples)


def _collect_parameter_stats(policy: torch.nn.Module) -> Dict[str, Any]:
    """Collect total/actor/critic parameter counts and module breakdown."""
    total = 0
    trainable = 0
    actor_total = 0
    critic_total = 0
    other_total = 0
    breakdown: Dict[str, int] = {}

    for name, param in policy.named_parameters():
        count = int(param.numel())
        total += count
        if param.requires_grad:
            trainable += count

        prefix = name.split(".")[0] if "." in name else name
        breakdown[prefix] = breakdown.get(prefix, 0) + count

        if name.startswith("actor_") or name == "log_std" or name.startswith("return_pred_head"):
            actor_total += count
        elif name.startswith("critic_"):
            critic_total += count
        else:
            other_total += count

    sorted_breakdown = dict(
        sorted(breakdown.items(), key=lambda item: item[1], reverse=True)
    )
    return {
        "total": total,
        "trainable": trainable,
        "actor_total": actor_total,
        "critic_total": critic_total,
        "shared_or_other_total": other_total,
        "breakdown": sorted_breakdown,
    }


# NOTE: SSE routes with specific paths MUST be defined BEFORE
# generic /{session_id}/... routes to avoid path conflicts


@router.post("/start")
async def start_training(request: TrainingRequest):
    """Start a new training session."""
    manager = get_training_manager()

    # Also register with gateway for event-driven SSE updates
    from training.gateway import get_training_gateway

    try:
        config = request.to_system_config()
        session_id = manager.create_session(config)

        # Register session with gateway for event-driven WebSocket updates
        gateway = get_training_gateway()
        gateway.register_session(session_id, config=config.to_dict() if hasattr(config, 'to_dict') else request.stock_code)
        # Start the gateway watcher if not already running
        await gateway.start_watcher()

        # Ensure Dual-Layer config is persisted and passed to train_process
        session = manager.sessions.get(session_id)
        if session and session.config_dict is not None:
            session.config_dict.update({
                'use_dual_layer': request.use_dual_layer,
                'reward_lr': request.reward_lr,
                'reward_buffer_size': request.reward_buffer_size,
                'reward_frequency': request.reward_frequency,
                'reward_hidden_dim': request.reward_hidden_dim,
                'reward_encode_dim': request.reward_encode_dim,
                'reward_use_transformer': request.reward_use_transformer,
                'reward_transformer_heads': request.reward_transformer_heads,
                'reward_transformer_layers': request.reward_transformer_layers,
                'reward_transformer_dropout': request.reward_transformer_dropout,
                'reward_transformer_pooling': request.reward_transformer_pooling,
                # Return Prediction configuration
                'return_prediction': request.return_prediction,
                # Reward mode configuration
                'reward_mode': request.reward_mode,
                'default_alpha_benchmark_exposure': request.default_alpha_benchmark_exposure,
                'default_drawdown_weight': request.default_drawdown_weight,
                'default_invalid_action_penalty': request.default_invalid_action_penalty,
                'default_invalid_action_scale': request.default_invalid_action_scale,
                'default_invalid_action_cap': request.default_invalid_action_cap,
                'default_flat_noop_penalty_warmup': request.default_flat_noop_penalty_warmup,
                'default_flat_noop_penalty_scale': request.default_flat_noop_penalty_scale,
                'default_flat_noop_penalty_cap': request.default_flat_noop_penalty_cap,
                'entropy_coef': request.entropy_coef,
                'entropy_coef_end': request.entropy_coef_end,
                'entropy_decay_steps': request.entropy_decay_steps,
                # Optional pretrained weights
                'resume_from': request.resume_from
            })

        # Start training in background, passing resume_from if specified
        success = manager.start_training(session_id, resume_from=request.resume_from)

        if success:
            # Publish init event to Event Bus for SSE
            from streaming.sse_endpoint import publish_sse_event, EventDomain, EventType
            try:
                publish_sse_event(
                    session_id=session_id,
                    event_type="init",
                    payload={
                        "session_id": session_id,
                        "status": "started",
                        "config": {
                            "stock_code": request.stock_code,
                            "env_name": config.get_env_name()
                        },
                        "resume_from": request.resume_from
                    },
                    domain=EventDomain.TRAINING.value
                )
            except Exception as e:
                print(f"[Training] Warning: Failed to publish init event: {e}")

            return {
                "status": "started",
                "session_id": session_id,
                "message": "Training started successfully",
                "config": {
                    "stock_code": request.stock_code,
                    "env_name": config.get_env_name()
                },
                "resume_from": request.resume_from,
                "websocket_url": f"/api/training/ws/{session_id}",
                "sse_url": f"/api/training/stream/{session_id}"
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to start training")

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/model-profile")
async def profile_training_model(request: ModelProfileRequest):
    """Profile model parameter count and forward latency using model hyperparameters only."""
    if not request.include_actor and not request.include_critic:
        raise HTTPException(
            status_code=400,
            detail="At least one of include_actor/include_critic must be true",
        )

    try:
        from agents.ppo import PPOAgent

        model_config = _build_model_config_from_profile(request)
        training_config = TrainingConfig()
        state_dim = int(request.feature_dim)

        device = _resolve_profile_device(request.device)
        agent = PPOAgent(
            state_dim=state_dim,
            training_config=training_config,
            model_config=model_config,
            device=device,
            continuous=True,
        )
        policy = agent.policy
        policy.eval()

        seq_len = int(request.seq_len)
        batch_size = int(request.batch_size)
        x = torch.randn(batch_size, seq_len, state_dim, device=device)
        use_cuda_sync = device.type == "cuda"

        latency_actor = None
        latency_critic = None
        latency_actor_critic = None

        if request.include_actor:
            latency_actor = _profile_latency(
                lambda: policy.actor_forward(x),
                warmup_iters=request.warmup_iters,
                measure_iters=request.measure_iters,
                use_cuda_sync=use_cuda_sync,
            )
        if request.include_critic:
            latency_critic = _profile_latency(
                lambda: policy.critic_forward(x),
                warmup_iters=request.warmup_iters,
                measure_iters=request.measure_iters,
                use_cuda_sync=use_cuda_sync,
            )
        if request.include_actor and request.include_critic:
            latency_actor_critic = _profile_latency(
                lambda: (policy.actor_forward(x), policy.critic_forward(x)),
                warmup_iters=request.warmup_iters,
                measure_iters=request.measure_iters,
                use_cuda_sync=use_cuda_sync,
            )

        return {
            "architecture": model_config.architecture,
            "device_requested": request.device,
            "device_used": device.type,
            "state_shape": {
                "batch_size": batch_size,
                "seq_len": seq_len,
                "feature_dim": state_dim,
            },
            "parameter_count": _collect_parameter_stats(policy),
            "latency_ms": {
                "actor": latency_actor,
                "critic": latency_critic,
                "actor_critic": latency_actor_critic,
            },
            "benchmark_meta": {
                "warmup_iters": request.warmup_iters,
                "measure_iters": request.measure_iters,
                "torch_num_threads": torch.get_num_threads(),
                "timestamp": datetime.now().isoformat(),
            },
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Model profile failed: {str(e)}")


# Import required for SSE endpoints
from streaming.sse_endpoint import (
    create_sse_response,
    get_last_event_id_from_request,
    publish_sse_event,
    SSEConfig,
    EventDomain,
    EventType
)
from streaming.event_bus import get_event_bus
from training.gateway import get_training_gateway


# SSE endpoint for training stream - MUST be before /{session_id}/... routes
@router.get("/stream/{session_id}")
async def training_stream(request: Request, session_id: str):
    """
    SSE endpoint for training real-time updates.

    Features:
    - Real-time progress updates (episode, step, metrics)
    - Event types: init, progress, metric, completed, error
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

    # Subscribe to training events from gateway
    gateway = get_training_gateway()
    await gateway.subscribe_to_events(session_id, event_queue)

    return create_sse_response(
        session_id=session_id,
        domain=EventDomain.TRAINING.value,
        request=request,
        event_bus=event_bus,
        config=SSEConfig(heartbeat_interval=15),
        last_event_id=last_event_id,
        event_queue=event_queue
    )


@router.post("/{session_id}/stop")
async def stop_training(session_id: str):
    """Stop a running training session."""
    manager = get_training_manager()
    
    success = await asyncio.to_thread(manager.stop_training, session_id)
    
    if success:
        return {"status": "stopping", "session_id": session_id}
    else:
        raise HTTPException(status_code=404, detail="Session not found")


@router.post("/{session_id}/resume")
async def resume_training(session_id: str, request: TrainingRequest):
    """Resume training with saved config as base + explicit request overrides."""
    manager = get_training_manager()
    
    # Check if session exists
    if session_id not in manager.sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    session = manager.sessions[session_id]
    
    # Check if session is not already running
    if session.status == TrainingStatus.RUNNING:
        raise HTTPException(status_code=400, detail="Session is already running")
    
    try:
        # Base config comes from persisted state first, then in-memory session.
        state = await asyncio.to_thread(load_state_from_file, session_id, include_metrics=False) or {}
        persisted_config = state.get("config") if isinstance(state, dict) else None
        base_config = (
            persisted_config
            if isinstance(persisted_config, dict) and persisted_config
            else (session.config_dict if isinstance(session.config_dict, dict) else {})
        )
        explicit_overrides = _request_to_explicit_dict(request)
        effective_config = _build_effective_resume_config(base_config, explicit_overrides)

        # Update session runtime config
        session.config = TrainingRequest(**effective_config).to_system_config()
        session.config_dict = effective_config
        session.error_message = None

        # Clear stale error state and persist effective config before relaunch.
        if isinstance(state, dict) and state:
            state["config"] = effective_config
            state["error_message"] = None
            state["stop_requested"] = False
            for key in ("error_type", "error_traceback", "exit_code"):
                state.pop(key, None)
            await asyncio.to_thread(save_state_to_file, session_id, state)
        
        # Start training with resume flag
        success = await asyncio.to_thread(manager.resume_training, session_id)
        
        if success:
            return {
                "status": "resumed",
                "session_id": session_id,
                "message": "Training resumed in same session"
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to resume training")
            
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{session_id}/status")
async def get_training_status(session_id: str):
    """Get status of a training session."""
    manager = get_training_manager()
    
    status = await asyncio.to_thread(manager.get_session_status, session_id)
    
    if status:
        return status
    else:
        raise HTTPException(status_code=404, detail="Session not found")


@router.get("/sessions")
async def list_sessions(
    refresh: bool = Query(False, description="Refresh session metadata from disk before listing"),
    limit: int = Query(50, ge=1, le=500, description="Maximum number of sessions to return"),
):
    """List all training sessions."""
    if not refresh:
        return await asyncio.to_thread(_list_recent_session_summaries, limit)

    manager = get_training_manager()
    return await asyncio.to_thread(manager.list_sessions, refresh=True, limit=limit)


@router.get("/{session_id}/metrics")
async def get_training_metrics(session_id: str):
    """Get metrics history for a training session."""
    manager = get_training_manager()

    metrics = await asyncio.to_thread(manager.get_metrics_history, session_id)

    if metrics is not None:
        # Read metrics from JSONL sidecars and metadata from main file
        def _load_metrics():
            return {
                "metrics_stage1": read_metrics_jsonl(TRAINING_STATE_DIR, session_id, "metrics_history_stage1"),
                "metrics_stage2": read_metrics_jsonl(TRAINING_STATE_DIR, session_id, "metrics_history_stage2"),
                "metrics_stage1_val": read_metrics_jsonl(TRAINING_STATE_DIR, session_id, "stage1_val_metrics_history"),
                "episode_history": read_metrics_jsonl(TRAINING_STATE_DIR, session_id, "episode_history"),
            }

        sidecar_metrics = await asyncio.to_thread(_load_metrics)
        state = await asyncio.to_thread(load_state_from_file, session_id, include_metrics=False)

        return {
            "session_id": session_id,
            "metrics_count": len(metrics),
            "metrics": metrics,
            "metrics_stage1": sidecar_metrics["metrics_stage1"],
            "metrics_stage2": sidecar_metrics["metrics_stage2"],
            "metrics_stage1_val": sidecar_metrics["metrics_stage1_val"],
            "stage1_sampling": state.get('stage1_sampling') if state else None,
            "current_stage": state.get('current_stage') if state else None,
            "stage1_completed": bool(state.get('stage1_completed')) if state else False,
            "stage_switch_step": state.get('stage_switch_step') if state else None,
            "stage1_train_steps_done": int(state.get('stage1_train_steps_done', 0)) if state else 0,
            "stage1_round": int(state.get('stage1_round', 0)) if state else 0,
            "stage1_val_last_step": int(state.get('stage1_val_last_step', 0)) if state else 0,
            "episode_history": sidecar_metrics["episode_history"]
        }
    else:
        raise HTTPException(status_code=404, detail="Session not found")


@router.get("/{session_id}/detail")
async def get_session_detail(session_id: str):
    """Get full session detail including config and metrics."""
    state_file = await asyncio.to_thread(get_state_file, session_id)

    if not state_file.exists():
        raise HTTPException(status_code=404, detail="Session not found")

    state = await asyncio.to_thread(load_state_from_file, session_id, include_metrics=True)
    if state is None:
        raise HTTPException(
            status_code=503,
            detail="Session state is being updated. Please retry shortly."
        )
    return state


@router.delete("/sessions/failed")
async def delete_failed_sessions():
    """
    Delete abnormal single-stock training sessions.

    Deletes failed/cancelled/stopped/stale sessions and running sessions whose
    recorded PID is no longer alive. Keeps completed, pending, paused, and
    running sessions with live processes.
    """

    def _collect_and_delete():
        state_dir = TRAINING_STATE_DIR
        deleted_sessions = []
        deleted_files = []
        skipped_sessions = []
        seen = set()

        state_files = sorted(state_dir.glob("*.json")) if state_dir.exists() else []
        for state_file in state_files:
            if state_file.is_dir():
                continue
            session_id = state_file.stem
            seen.add(session_id)
            state = load_state_from_file(session_id, include_metrics=False)
            if _is_deletable_abnormal_session(state):
                files = _delete_session_files(session_id)
                if files:
                    deleted_sessions.append({
                        "session_id": session_id,
                        "status": (state or {}).get("status", "unreadable"),
                        "pid": (state or {}).get("pid"),
                        "files": files,
                    })
                    deleted_files.extend(files)
            else:
                skipped_sessions.append({
                    "session_id": session_id,
                    "status": (state or {}).get("status", "unknown"),
                    "pid": (state or {}).get("pid"),
                })

        manager = get_training_manager()
        for session_id, session in list(manager.sessions.items()):
            if session_id in seen:
                continue
            state = session.to_dict()
            if _is_deletable_abnormal_session(state):
                files = _delete_session_files(session_id)
                if files or session_id in manager.sessions:
                    deleted_sessions.append({
                        "session_id": session_id,
                        "status": state.get("status", "unknown"),
                        "pid": state.get("pid"),
                        "files": files,
                    })
                    deleted_files.extend(files)

        return {
            "deleted_count": len(deleted_sessions),
            "deleted_sessions": deleted_sessions,
            "deleted_files": deleted_files,
            "skipped_count": len(skipped_sessions),
            "message": f"已删除 {len(deleted_sessions)} 个异常训练会话",
        }

    result = await asyncio.to_thread(_collect_and_delete)
    for item in result.get("deleted_sessions", []):
        _remove_session_from_runtime(item["session_id"])
    return result


@router.delete("/{session_id}")
async def delete_session(session_id: str):
    """Delete a training session and its state file."""
    deleted_files = await asyncio.to_thread(_delete_session_files, session_id)
    _remove_session_from_runtime(session_id)
    
    if deleted_files:
        return {"status": "deleted", "files": deleted_files}
    else:
        raise HTTPException(status_code=404, detail="Session not found")



@router.get("/{session_id}/episode/{episode_num}")
async def get_episode_detail(session_id: str, episode_num: int):
    """Get detailed trajectory for a specific episode."""
    detail_path = TRAINING_STATE_DIR / "details" / session_id / f"ep_{episode_num}.json"
    
    if not detail_path.exists():
        raise HTTPException(status_code=404, detail="Episode details not found")
        
    try:
        def _load_episode():
            with open(detail_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        data = await asyncio.to_thread(_load_episode)
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load episode details: {str(e)}")


@router.get("/{session_id}/loss-chart")
async def get_loss_chart(session_id: str):
    """Get training loss chart data."""
    manager = get_training_manager()
    from ...analysis.visualizer import ChartGenerator
    
    metrics = await asyncio.to_thread(manager.get_metrics_history, session_id)
    
    if metrics is None:
        raise HTTPException(status_code=404, detail="Session not found")
    
    generator = ChartGenerator()
    chart_data = generator.generate_training_loss_chart_data(metrics)

    return chart_data


# ==================== Push Output Compatible Endpoint ====================
# This endpoint provides compatibility for output push scenarios
# and serves as an alternative to SSE streaming for specific use cases


class PushOutputRequest(BaseModel):
    """Request to push output data to a session."""

    session_id: str = Field(..., description="Target session ID")
    event_type: str = Field(..., description="Event type (e.g., progress, output, error)")
    data: Dict[str, Any] = Field(default_factory=dict, description="Event data payload")


@router.post("/push-output")
@router.post("")  # Also accept empty path for compatibility
async def push_output(request: PushOutputRequest):
    """Push output data to a training session.

    This endpoint allows external processes to push output data to a session,
    which will be distributed to connected clients via SSE/WebSocket.

    Note: The full path is /api/training/push-output. If you're calling /api/push-output
    and getting 404, update your client to use the correct path.

    Args:
        request: PushOutputRequest containing session_id, event_type, and data

    Returns:
        Success response with event_id
    """
    manager = get_training_manager()

    # Debug: Log the push-output call
    print(f"[PushOutput] Received push-output request: session={request.session_id}, type={request.event_type}")

    # Verify session exists
    if request.session_id not in manager.sessions:
        raise HTTPException(status_code=404, detail=f"Session {request.session_id} not found")

    # Create event data
    event_data = {
        "type": request.event_type,
        "session_id": request.session_id,
        "data": request.data,
        "timestamp": datetime.now().isoformat()
    }

    # Try to broadcast via session manager (WebSocket fallback)
    try:
        # Training uses a different broadcast mechanism - update state file for clients to pick up
        # This triggers clients to refresh from state file
        session = manager.sessions[request.session_id]
        await asyncio.to_thread(session.update_from_state_file)
    except Exception as e:
        # Log but don't fail
        print(f"[PushOutput] Session update failed: {e}")

    return {
        "status": "ok",
        "session_id": request.session_id,
        "event_type": request.event_type,
        "message": "Output pushed successfully"
    }
