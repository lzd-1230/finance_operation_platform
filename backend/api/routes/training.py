"""
Training management API routes.
"""

import os
import sys
from typing import Optional, List, Dict, Any
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect, Request
from pydantic import BaseModel
import asyncio
import json
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core.config import SystemConfig, TrainingConfig, ModelConfig, EnvConfig
from training.trainer import (
    TrainingManager,
    get_training_manager,
    TrainingStatus,
    get_state_file,
    load_state_from_file
)
from training.callbacks import WebSocketCallback

router = APIRouter()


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
    lr_critic: float = 0.0001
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

    # Large Buffer Mode parameters
    large_buffer_mode: bool = False
    buffer_size: int = 2048
    mini_batch_size: int = 64
    use_gae: bool = True
    gae_lambda: float = 0.95
    normalize_advantage: bool = True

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
                normalize_advantage=self.normalize_advantage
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


@router.post("/start")
async def start_training(request: TrainingRequest):
    """Start a new training session."""
    manager = get_training_manager()

    # Also register with gateway for event-driven WebSocket updates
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


@router.post("/{session_id}/stop")
async def stop_training(session_id: str):
    """Stop a running training session."""
    manager = get_training_manager()
    
    success = manager.stop_training(session_id)
    
    if success:
        return {"status": "stopping", "session_id": session_id}
    else:
        raise HTTPException(status_code=404, detail="Session not found")


@router.post("/{session_id}/resume")
async def resume_training(session_id: str, request: TrainingRequest):
    """Resume training in an existing session with updated config."""
    manager = get_training_manager()
    
    # Check if session exists
    if session_id not in manager.sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    session = manager.sessions[session_id]
    
    # Check if session is not already running
    if session.status == TrainingStatus.RUNNING:
        raise HTTPException(status_code=400, detail="Session is already running")
    
    try:
        # Update session config
        config = request.to_system_config()
        session.config = config
        session.config_dict = {
            'stock_code': request.stock_code,
            'seq_length': request.seq_length,
            'initial_balance': request.initial_balance,
            'initial_stock_owned': request.initial_stock_owned,
            'K_epochs': request.K_epochs,
            'eps_clip': request.eps_clip,
            'gamma': request.gamma,
            'lr_actor': request.lr_actor,
            'lr_critic': request.lr_critic,
            'update_num': request.update_num,
            'episode_num': request.episode_num,
            'step_num': request.step_num,
            'hidden_dim': request.hidden_dim,
            'residual_num_lstm': request.residual_num_lstm,
            'residual_num_fc': request.residual_num_fc,
            'dropout_lstm': request.dropout,
            'random_init': request.random_init,
            'use_per': request.use_per,
            'per_batch_size': request.per_batch_size,
            'large_buffer_mode': request.large_buffer_mode,
            'buffer_size': request.buffer_size,
            'mini_batch_size': request.mini_batch_size,
            'use_gae': request.use_gae,
            'gae_lambda': request.gae_lambda,
            'normalize_advantage': request.normalize_advantage,
            # Dual-Layer Reward Function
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
            # Optional pretrained weights
            'resume_from': request.resume_from
        }
        
        # Start training with resume flag
        success = manager.resume_training(session_id)
        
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
    
    status = manager.get_session_status(session_id)
    
    if status:
        return status
    else:
        raise HTTPException(status_code=404, detail="Session not found")


@router.get("/sessions")
async def list_sessions():
    """List all training sessions."""
    manager = get_training_manager()
    return manager.list_sessions()


@router.get("/{session_id}/metrics")
async def get_training_metrics(session_id: str):
    """Get metrics history for a training session."""
    manager = get_training_manager()
    
    metrics = manager.get_metrics_history(session_id)
    
    if metrics is not None:
        # Also get episode history for real-time episode stats
        state = load_state_from_file(session_id)
        episode_history = state.get('episode_history', []) if state else []
        
        return {
            "session_id": session_id,
            "metrics_count": len(metrics),
            "metrics": metrics,
            "metrics_stage1": state.get('metrics_history_stage1', []) if state else [],
            "metrics_stage2": state.get('metrics_history_stage2', []) if state else [],
            "metrics_stage1_val": state.get('stage1_val_metrics_history', []) if state else [],
            "stage1_sampling": state.get('stage1_sampling') if state else None,
            "current_stage": state.get('current_stage') if state else None,
            "stage1_completed": bool(state.get('stage1_completed')) if state else False,
            "stage_switch_step": state.get('stage_switch_step') if state else None,
            "stage1_train_steps_done": int(state.get('stage1_train_steps_done', 0)) if state else 0,
            "stage1_round": int(state.get('stage1_round', 0)) if state else 0,
            "stage1_val_last_step": int(state.get('stage1_val_last_step', 0)) if state else 0,
            "episode_history": episode_history
        }
    else:
        raise HTTPException(status_code=404, detail="Session not found")


@router.get("/{session_id}/detail")
async def get_session_detail(session_id: str):
    """Get full session detail including config."""
    state_file = get_state_file(session_id)

    if not state_file.exists():
        raise HTTPException(status_code=404, detail="Session not found")

    state = load_state_from_file(session_id)
    if state is None:
        raise HTTPException(
            status_code=503,
            detail="Session state is being updated. Please retry shortly."
        )
    return state


@router.delete("/{session_id}")
async def delete_session(session_id: str):
    """Delete a training session and its state file."""
    from pathlib import Path
    from training.state_io import get_stop_signal_file
    
    state_dir = Path("./training_state")
    state_file = state_dir / f"{session_id}.json"
    checkpoint_file = state_dir / f"{session_id}_checkpoint.pth"
    stop_signal_file = get_stop_signal_file(state_dir, session_id)
    
    deleted_files = []
    
    if state_file.exists():
        state_file.unlink()
        deleted_files.append(str(state_file))
    
    import shutil

    if checkpoint_file.exists():
        checkpoint_file.unlink()
        deleted_files.append(str(checkpoint_file))

    if stop_signal_file.exists():
        stop_signal_file.unlink()
        deleted_files.append(str(stop_signal_file))
    
    # Delete details directory
    details_dir = Path("training_state/details") / session_id
    if details_dir.exists() and details_dir.is_dir():
        shutil.rmtree(details_dir)
        deleted_files.append(str(details_dir))
    
    # Remove from manager's sessions dict
    manager = get_training_manager()
    if session_id in manager.sessions:
        del manager.sessions[session_id]
    
    if deleted_files:
        return {"status": "deleted", "files": deleted_files}
    else:
        raise HTTPException(status_code=404, detail="Session not found")



@router.get("/{session_id}/episode/{episode_num}")
async def get_episode_detail(session_id: str, episode_num: int):
    """Get detailed trajectory for a specific episode."""
    detail_path = Path("training_state/details") / session_id / f"ep_{episode_num}.json"
    
    if not detail_path.exists():
        raise HTTPException(status_code=404, detail="Episode details not found")
        
    try:
        with open(detail_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load episode details: {str(e)}")


@router.get("/{session_id}/loss-chart")
async def get_loss_chart(session_id: str):
    """Get training loss chart data."""
    manager = get_training_manager()
    from ...analysis.visualizer import ChartGenerator
    
    metrics = manager.get_metrics_history(session_id)
    
    if metrics is None:
        raise HTTPException(status_code=404, detail="Session not found")
    
    generator = ChartGenerator()
    chart_data = generator.generate_training_loss_chart_data(metrics)
    
    return chart_data


# Import training gateway for event-driven WebSocket
from training.gateway import get_training_gateway, TrainingGatewayStatus
from streaming.sse_endpoint import (
    create_sse_response,
    get_last_event_id_from_request,
    publish_sse_event,
    SSEConfig,
    EventDomain,
    EventType
)
from streaming.event_bus import get_event_bus

# SSE endpoint for training stream - replaces WebSocket for most use cases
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


# Legacy WebSocket connections (for backward compatibility during transition)
# DEPRECATED: Use /api/training/stream/{session_id} SSE endpoint instead
_ws_connections: Dict[str, List[WebSocket]] = {}


@router.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    """DEPRECATED: WebSocket endpoint for real-time training updates.

    WARNING: This endpoint is deprecated. Use SSE endpoint instead:
    GET /api/training/stream/{session_id}

    Features (deprecated):
    - Registers connection with gateway for broadcast
    - Receives immediate updates when training state changes
    - Supports multiple concurrent clients per session

    Migration: Replace WebSocket with SSE for better compatibility and simpler client code.
    """
    # Get gateway
    gateway = get_training_gateway()

    # Accept connection
    await websocket.accept()
    print(f"[Training WS] New connection for session: {session_id}")

    # Register with gateway
    registered = await gateway.add_websocket(session_id, websocket)
    if not registered:
        print(f"[Training WS] Session {session_id} not found")
        await websocket.close(code=4004, reason="Session not found")
        return

    # Send initial status
    session = gateway.get_session(session_id)
    if session:
        initial_data = session.to_progress_dict()
        # Also get full status from manager
        manager = get_training_manager()
        full_status = manager.get_session_status(session_id)
        if full_status:
            initial_data.update({
                "config": full_status.get("config"),
                "model_path": full_status.get("model_path"),
                "partial_weight_loaded": full_status.get("partial_weight_loaded"),
            })
        await websocket.send_json(initial_data)
        print(f"[Training WS] Initial status sent: step={session.current_step}")

    try:
        # Keep connection alive - updates come via gateway broadcast
        while True:
            await asyncio.sleep(60)  # Long sleep, updates are event-driven
            # Send heartbeat to keep connection alive
            try:
                await websocket.send_json({"type": "heartbeat", "timestamp": datetime.now().isoformat()})
            except Exception:
                # Connection closed
                break

    except WebSocketDisconnect:
        print(f"[Training WS] Client disconnected: {session_id}")
    except Exception as e:
        print(f"[Training WS] Error: {e}")
    finally:
        # Cleanup
        await gateway.remove_websocket(session_id, websocket)
        # Remove from legacy connections too
        if session_id in _ws_connections:
            _ws_connections[session_id] = [ws for ws in _ws_connections[session_id] if ws != websocket]


async def broadcast_to_session(session_id: str, message: dict):
    """Broadcast message to all WebSocket connections for a session.

    Supports both new gateway and legacy connection list.
    """
    # Try gateway first
    gateway = get_training_gateway()
    await gateway.broadcast_message(session_id, message)

    # Also support legacy connections
    if session_id in _ws_connections:
        for ws in _ws_connections[session_id]:
            try:
                await ws.send_json(message)
            except Exception:
                pass
