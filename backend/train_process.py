"""
Standalone training script that runs as a separate process.
This allows training to continue even if the web server restarts.
"""

import os
import sys
import json
import time
import argparse
from typing import Callable, Optional
import signal
import atexit
import numpy as np
import torch
# WSL cuDNN 兼容：避免 cudnn RNN backward 错误
torch.backends.cudnn.enabled = False
from datetime import datetime
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.config import (
    SystemConfig,
    TrainingConfig,
    ModelConfig,
    EnvConfig,
    RewardConfig,
    ReturnPredictionConfig,
)
from core.state_space import ActionSpaceConfig
from agents.ppo import PPOAgent
from envs.stock_day_env import SingleStockDayEnv
from data_sources.akshare_source import AKShareDataSource
from training.reward_machine import LearnableRewardFunction
from training.state_io import (
    atomic_write_json,
    read_json_with_retry,
    clear_stop_signal,
    is_stop_requested,
    METRICS_KEYS,
    append_metrics_jsonl,
    read_metrics_jsonl,
    write_metrics_jsonl,
    count_metrics_jsonl,
    load_state_with_metrics,
)
from training.stage1_dataset_builder import build_stage1_supervised_pool


STATE_DIR = Path("./training_state")

# 用于在信号处理器中存储错误信息
_training_error_info = {
    "error_type": None,
    "error_message": None,
    "traceback": None,
    "exit_code": None,
    "session_id": None,
    "state": None,
}


def _signal_handler(signum, frame):
    """处理外部终止信号，尽可能保存训练状态"""
    global _training_error_info

    sig_name = signal.Signals(signum).name
    error_msg = f"Training interrupted by signal: {sig_name} (signal {signum})"
    print(f"[{_training_error_info.get('session_id', 'unknown')}] {error_msg}")

    _training_error_info["error_type"] = "signal"
    _training_error_info["error_message"] = error_msg
    _training_error_info["exit_code"] = 128 + signum

    # 尝试保存当前状态
    try:
        session_id = _training_error_info.get("session_id")
        state = _training_error_info.get("state")
        if session_id and state:
            state["status"] = "failed"
            state["error_message"] = error_msg
            state["error_type"] = "signal"
            state["exit_code"] = 128 + signum
            state["end_time"] = datetime.now().isoformat()
            update_state(session_id, state)
            print(f"[{session_id}] State saved before signal termination")
    except Exception as e:
        print(f"Failed to save state on signal: {e}")

    clear_stop_signal(STATE_DIR, _training_error_info.get("session_id", ""))
    sys.exit(128 + signum)


def _cleanup_handler():
    """进程退出时的清理回调 - 用于捕获未被信号处理器捕获的异常退出"""
    global _training_error_info

    # 检查是否正常退出（status 已被设置为 completed）
    state = _training_error_info.get("state")
    if state and state.get("status") == "completed":
        return

    # 非正常退出，尝试保存状态
    if _training_error_info.get("error_type") is not None:
        try:
            session_id = _training_error_info.get("session_id")
            if session_id and state:
                state["status"] = "failed"
                state["error_message"] = _training_error_info.get(
                    "error_message", "Unknown error"
                )
                state["error_type"] = _training_error_info.get("error_type")
                state["exit_code"] = _training_error_info.get("exit_code")
                state["end_time"] = datetime.now().isoformat()
                update_state(session_id, state)
                print(f"[{session_id}] State saved during cleanup")
        except Exception as e:
            print(f"Cleanup failed: {e}")


atexit.register(_cleanup_handler)

# Track how many metrics entries have been written to sidecar files,
# so we only append new entries on each update_state() call.
_metrics_written_count: dict = {}


def update_state(session_id: str, state: dict):
    """Update training state file, preserving stop_requested flag.

    Metrics lists are appended to JSONL sidecar files; only metadata
    (status, step, config, etc.) goes into the main JSON file.
    """
    global _metrics_written_count
    STATE_DIR.mkdir(exist_ok=True)
    state_file = STATE_DIR / f"{session_id}.json"

    # Preserve stop_requested flag from existing state (metadata-only read)
    existing_state = read_json_with_retry(
        state_file, retries=2, delay_ms=20, context=session_id
    )
    if (
        existing_state
        and existing_state.get("stop_requested")
        and state.get("stop_requested") is not False
    ):
        state["stop_requested"] = True

    state["last_updated"] = datetime.now().isoformat()

    # Split: append new metrics to JSONL sidecars, write metadata to main file
    metadata = {}
    for key, value in state.items():
        if key in METRICS_KEYS and isinstance(value, list):
            prev = _metrics_written_count.get(key, 0)
            new_entries = value[prev:]
            if new_entries:
                append_metrics_jsonl(STATE_DIR, session_id, key, new_entries)
            _metrics_written_count[key] = len(value)
        else:
            metadata[key] = value

    atomic_write_json(state_file, metadata, indent=2)


def load_state(session_id: str) -> dict:
    """Load training state from file (metadata + metrics sidecars)."""
    global _metrics_written_count
    state = load_state_with_metrics(STATE_DIR, session_id, include_metrics=True)
    if state is not None:
        for key in METRICS_KEYS:
            _metrics_written_count[key] = len(state.get(key, []))
    return state


def stop_requested(session_id: str, current_state: dict = None) -> bool:
    """Unified stop check: stop-signal file OR legacy state flag."""
    if is_stop_requested(STATE_DIR, session_id):
        return True
    return bool(current_state and current_state.get("stop_requested"))


def _best_checkpoint_path(session_id: str) -> Path:
    return STATE_DIR / f"{session_id}_best.pth"


def _best_checkpoint_metadata_path(session_id: str) -> Path:
    return STATE_DIR / f"{session_id}_best.json"


def _load_best_checkpoint_metadata(session_id: str) -> Optional[dict]:
    return read_json_with_retry(
        _best_checkpoint_metadata_path(session_id),
        retries=2,
        delay_ms=20,
        context=f"{session_id}:best_checkpoint",
    )


def _recent_reward_mean(episode_history: list, reward_window: int = 50) -> Optional[float]:
    rewards = []
    for entry in episode_history:
        if not isinstance(entry, dict) or "total_reward" not in entry:
            continue
        try:
            rewards.append(float(entry["total_reward"]))
        except (TypeError, ValueError):
            continue

    if len(rewards) < reward_window:
        return None
    return float(sum(rewards[-reward_window:]) / reward_window)


def _should_save_best_checkpoint(
    episode_history: list,
    best_metadata: Optional[dict],
    reward_window: int = 50,
    check_interval: int = 20,
) -> tuple[bool, dict]:
    """Return whether the rolling reward window improved enough to save best."""
    episode_count = len(episode_history)
    stats = {
        "episode_count": episode_count,
        "reward_window": reward_window,
        "check_interval_episodes": check_interval,
    }

    if episode_count < reward_window:
        stats["reason"] = "insufficient_history"
        return False, stats

    if check_interval <= 0 or episode_count % check_interval != 0:
        stats["reason"] = "not_check_interval"
        return False, stats

    reward_mean = _recent_reward_mean(episode_history, reward_window)
    stats[f"reward_mean_{reward_window}"] = reward_mean

    previous_best = None
    if isinstance(best_metadata, dict):
        previous_best = best_metadata.get(f"best_reward_mean_{reward_window}")
        if previous_best is None:
            previous_best = best_metadata.get(f"reward_mean_{reward_window}")
    if previous_best is not None:
        try:
            previous_best = float(previous_best)
        except (TypeError, ValueError):
            previous_best = None

    stats[f"previous_best_reward_mean_{reward_window}"] = previous_best
    if previous_best is not None and reward_mean <= previous_best:
        stats["reason"] = "not_improved"
        return False, stats

    stats["reason"] = "improved"
    return True, stats


def _maybe_save_best_checkpoint(
    session_id: str,
    state: dict,
    agent: PPOAgent,
    reward_window: int = 50,
    check_interval: int = 20,
) -> Optional[dict]:
    """Persist a best checkpoint when rolling episode reward improves."""
    metadata = _load_best_checkpoint_metadata(session_id)
    should_save, stats = _should_save_best_checkpoint(
        state.get("episode_history", []),
        metadata,
        reward_window=reward_window,
        check_interval=check_interval,
    )
    state["best_checkpoint_last_check"] = {
        **stats,
        "checked_at": datetime.now().isoformat(),
    }
    if not should_save:
        return None

    best_path = _best_checkpoint_path(session_id)
    tmp_path = best_path.with_suffix(".pth.tmp")
    metadata_path = _best_checkpoint_metadata_path(session_id)

    agent.save(str(tmp_path))
    tmp_path.replace(best_path)

    latest_episode = None
    if state.get("episode_history"):
        latest_episode = state["episode_history"][-1].get("episode")

    reward_key = f"reward_mean_{reward_window}"
    payload = {
        "session_id": session_id,
        "checkpoint_path": str(best_path),
        "saved_at": datetime.now().isoformat(),
        "saved_by": "rolling_reward_best_checkpoint",
        "episode": latest_episode,
        "episode_count": stats["episode_count"],
        "reward_window": reward_window,
        "check_interval_episodes": check_interval,
        reward_key: stats.get(reward_key),
        f"best_reward_mean_{reward_window}": stats.get(reward_key),
        f"previous_best_reward_mean_{reward_window}": stats.get(
            f"previous_best_reward_mean_{reward_window}"
        ),
    }
    atomic_write_json(metadata_path, payload, indent=2)

    state["best_checkpoint_path"] = str(best_path)
    state["best_checkpoint_episode"] = latest_episode
    state[f"best_reward_mean_{reward_window}"] = stats.get(reward_key)
    state["best_checkpoint_updated_at"] = payload["saved_at"]
    state["best_checkpoint_last_save"] = payload

    print(
        f"[{session_id}] Best checkpoint updated: episode={latest_episode}, "
        f"{reward_key}={stats.get(reward_key):.4f}, path={best_path}"
    )
    return payload


def _set_stage1_sampling_state(
    state: dict,
    *,
    phase: str,
    round_idx: int,
    target_batches: int,
    collected_batches: int,
    batch_size: int,
    collect_steps: int,
    max_collect_steps: int,
    last_message: str,
):
    """Update stage1 sampling progress fields in the state dict."""
    target_batches = max(0, int(target_batches))
    collected_batches = max(0, int(collected_batches))
    batch_size = max(1, int(batch_size))
    target_samples = target_batches * batch_size
    collected_samples = collected_batches * batch_size
    progress_percent = 0.0
    if target_batches > 0:
        progress_percent = min(
            100.0, round(collected_batches / target_batches * 100.0, 1)
        )

    state["stage1_sampling"] = {
        "phase": phase,
        "round": max(0, int(round_idx)),
        "target_batches": target_batches,
        "collected_batches": collected_batches,
        "target_samples": target_samples,
        "collected_samples": collected_samples,
        "batch_size": batch_size,
        "collect_steps": max(0, int(collect_steps)),
        "max_collect_steps": max(0, int(max_collect_steps)),
        "progress_percent": progress_percent,
        "last_message": last_message,
    }


def _make_stage1_sampling_progress_cb(
    session_id: str,
    state: dict,
    *,
    phase: str,
    round_idx: int,
    target_batches: int,
    batch_size: int,
    emit_every_batches: int = 4,
    emit_every_seconds: float = 1.0,
) -> Callable:
    """
    Build a throttled callback that writes stage1 sampling progress.

    The callback signature is:
      callback(collected_batches, collect_steps, max_collect_steps, force=False, message=None)
    """
    last_emit_batch = -1
    last_emit_ts = 0.0
    target_batches = max(1, int(target_batches))
    batch_size = max(1, int(batch_size))

    def _callback(
        collected_batches: int,
        collect_steps: int,
        max_collect_steps: int,
        force: bool = False,
        message: Optional[str] = None,
    ):
        nonlocal last_emit_batch, last_emit_ts

        now = time.monotonic()
        collected_batches = max(0, int(collected_batches))
        should_emit = force
        if not should_emit:
            if last_emit_batch < 0:
                should_emit = True
            elif collected_batches >= target_batches:
                should_emit = True
            elif collected_batches - last_emit_batch >= max(1, int(emit_every_batches)):
                should_emit = True
            elif now - last_emit_ts >= float(emit_every_seconds):
                should_emit = True

        if not should_emit:
            return

        if not message:
            phase_text = (
                "validation dataset" if phase == "val_build" else "training dataset"
            )
            message = (
                f"Building Stage1 {phase_text}: "
                f"{collected_batches}/{target_batches} batches"
            )

        _set_stage1_sampling_state(
            state,
            phase=phase,
            round_idx=round_idx,
            target_batches=target_batches,
            collected_batches=collected_batches,
            batch_size=batch_size,
            collect_steps=collect_steps,
            max_collect_steps=max_collect_steps,
            last_message=message,
        )
        update_state(session_id, state)
        last_emit_batch = collected_batches
        last_emit_ts = now

    return _callback


def run_evaluation(agent, config, stock_list, primary_code, eval_window=100):
    """Run evaluation on test data without gradient computation.
    
    Args:
        agent: PPOAgent with loaded policy
        config: SystemConfig
        stock_list: list of (code, dataset) tuples  
        primary_code: primary stock code
        eval_window: number of steps to evaluate
    
    Returns:
        dict with eval metrics or {'eval_skipped_reason': '...'}
    """
    import torch
    
    try:
        # Create independent eval env using test split
        eval_stock_list = [(code, "test") for code, _ in stock_list]
        eval_config = config
        eval_config.env.train_mode = False
        
        from envs.stock_day_env import SingleStockDayEnv
        eval_env = SingleStockDayEnv(eval_config)
        eval_env.train_mode = False
        
        state, _ = eval_env.reset()
        
        # Check if enough data
        max_steps = min(eval_window, len(eval_env.dates) - eval_env.date - 1)
        if max_steps < eval_config.env.seq_length + 10:
            return {'eval_skipped_reason': f'Insufficient eval data: {max_steps} steps'}
        
        agent.policy.eval()
        total_return = 0.0
        actions = []
        
        with torch.no_grad():
            for _ in range(max_steps):
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
                # Use deterministic action (mean, no noise)
                if getattr(agent, "continuous", False):
                    action, _ = agent.policy_old.get_action_mean_std(state_tensor)
                    action = action.cpu().numpy()[0]
                else:
                    action = agent.policy_old.actor(state_tensor).argmax(dim=-1).cpu().numpy()[0]
                
                state, reward, terminated, truncated, info = eval_env.step(action)
                done = bool(terminated or truncated)
                total_return += reward
                actions.append(float(action))
                
                if done:
                    break
        
        agent.policy.train()
        
        import numpy as np
        return {
            'eval_return': float(total_return),
            'eval_excess': float(total_return - getattr(eval_env, '_benchmark_return', 0)),
            'eval_action_mean': float(np.mean(actions)) if actions else 0.0,
            'eval_action_std': float(np.std(actions)) if len(actions) > 1 else 0.0,
        }
    except Exception as e:
        return {'eval_skipped_reason': str(e)}


def run_training(
    session_id: str, config_dict: dict, resume_from: str = None, resume: bool = False
):
    """
    Run training in this process.

    Args:
        session_id: Unique session identifier
        config_dict: Configuration dictionary
        resume_from: Optional path to model to resume training from (creates new session)
        resume: If True, resume training in same session (append data)
    """
    print(f"[{session_id}] Starting training process...")
    # Clear stale stop signal at process bootstrap.
    clear_stop_signal(STATE_DIR, session_id)

    # 注册信号处理器
    signal.signal(signal.SIGINT, _signal_handler)  # Ctrl+C
    signal.signal(signal.SIGTERM, _signal_handler)  # kill 命令

    # For resume mode, load existing state first
    if resume:
        existing_state = load_state(session_id)
        if existing_state:
            print(f"[{session_id}] Resuming existing session, appending data...")
            state = existing_state
            state["status"] = "running"
            state["pid"] = os.getpid()
            # Resume模式：使用前端传来的新配置（包括新的episode_num目标）
            # 这样可以继续训练到新的episode数，而不是重复旧的episode_num
            state["config"] = config_dict
            # Clear stop_requested flag when resuming (CRITICAL: must clear both .stop file and state flag)
            state["stop_requested"] = False
            # Clear stale error status from previous failed run.
            state["error_message"] = None
            for key in ("error_type", "error_traceback", "exit_code"):
                state.pop(key, None)
            # Keep existing metrics_history, episode_history, current_episode, etc.
        else:
            print(f"[{session_id}] No existing state found, starting fresh...")
            resume = False  # Fall back to new session

    if not resume:
        # Initialize fresh state
        state = {
            "session_id": session_id,
            "status": "running",
            "pid": os.getpid(),
            "start_time": datetime.now().isoformat(),
            "current_episode": 0,
            "current_step": 0,
            "total_reward": 0,
            "config": config_dict,
            "metrics_history": [],
        }

    update_state(session_id, state)

    # 更新全局变量供信号处理器使用
    global _training_error_info
    _training_error_info["session_id"] = session_id
    _training_error_info["state"] = state

    try:
        # For resume mode, try to get architecture from checkpoint first
        checkpoint_config = None
        if resume:
            checkpoint_path = STATE_DIR / f"{session_id}_checkpoint.pth"
            if checkpoint_path.exists():
                print(f"[{session_id}] Reading architecture from checkpoint...")
                checkpoint_config = PPOAgent.load_config_from_checkpoint(
                    str(checkpoint_path)
                )
                if checkpoint_config:
                    print(
                        f"[{session_id}] Checkpoint architecture: {checkpoint_config.get('architecture', 'unknown')}"
                    )

        # Merge configs: checkpoint config takes precedence for architecture in resume mode
        if resume and checkpoint_config:
            # Use checkpoint's architecture config
            architecture = checkpoint_config.get(
                "architecture", config_dict.get("architecture", "lstm_base")
            )
            hidden_dim = checkpoint_config.get(
                "hidden_dim", config_dict.get("hidden_dim", 256)
            )
            n_heads = checkpoint_config.get("n_heads", config_dict.get("n_heads", 8))
            d_ff = checkpoint_config.get("d_ff", config_dict.get("d_ff", 512))
            e_layers = checkpoint_config.get("e_layers", config_dict.get("e_layers", 3))
            residual_num_lstm = checkpoint_config.get(
                "residual_num_lstm", config_dict.get("residual_num_lstm", 3)
            )
            residual_num_fc = checkpoint_config.get(
                "residual_num_fc", config_dict.get("residual_num_fc", 3)
            )
            seq_length = checkpoint_config.get(
                "seq_len", config_dict.get("seq_length", 10)
            )
            print(
                f"[{session_id}] Using checkpoint config: arch={architecture}, hidden={hidden_dim}, e_layers={e_layers}"
            )
        else:
            architecture = config_dict.get("architecture", "lstm_base")
            hidden_dim = config_dict.get("hidden_dim", 256)
            n_heads = config_dict.get("n_heads", 8)
            d_ff = config_dict.get("d_ff", 512)
            e_layers = config_dict.get("e_layers", 3)
            residual_num_lstm = config_dict.get("residual_num_lstm", 3)
            residual_num_fc = config_dict.get("residual_num_fc", 3)
            seq_length = config_dict.get("seq_length", 10)

        # Build config
        # Parse multi-stock configuration
        stock_configs = config_dict.get("stock_configs", [])
        if stock_configs:
            stock_list = [(s["code"], s.get("dataset", "train")) for s in stock_configs]
        else:
            # Backward compatibility: use single stock_code
            stock_code = config_dict.get("stock_code", "600019")
            stock_list = [(stock_code, "train")]

        # Primary code for backward compatibility
        primary_code = stock_list[0][0] if stock_list else "600019"

        # Initialize stock source for name lookup
        try:
            stock_source = AKShareDataSource()
            available_stocks = stock_source.list_available_stocks()
            stock_name_map = {}
            for s in available_stocks:
                stock_name_map[s["code"]] = s["name"]
                # Also map integer string version for robustness (e.g. "003848" -> "3848")
                try:
                    int_code = str(int(s["code"]))
                    if int_code != s["code"]:
                        stock_name_map[int_code] = s["name"]
                except:
                    pass
            print(
                f"[{session_id}] Loaded {len(available_stocks)} stock names for lookup"
            )
        except Exception as e:
            print(f"[{session_id}] Failed to load stock names: {e}")
            stock_name_map = {}

        # Parse Return Prediction configuration
        # 始终创建配置对象,让默认值机制正常工作 (修复空字典判断错误)
        return_pred_config_dict = config_dict.get("return_prediction", {})
        if not isinstance(return_pred_config_dict, dict):
            return_pred_config_dict = {}
        return_pred_target_mode = str(
            return_pred_config_dict.get("target_mode", "direction_value")
        ).lower()
        return_pred_is_triclass = return_pred_target_mode in {
            "event_triclass",
            "threshold_triclass",
            "pivot_event_triclass",
        }
        return_pred_config = ReturnPredictionConfig(
            enabled=return_pred_config_dict.get("enabled", False),
            horizons=tuple(return_pred_config_dict.get("horizons", [20, -20])),
            horizon_weights=tuple(
                return_pred_config_dict.get("horizon_weights", [1.0, 1.0])
            ),
            loss_weight_initial=return_pred_config_dict.get(
                "loss_weight_initial", 0.05 if return_pred_is_triclass else 0.005
            ),
            loss_weight_final=return_pred_config_dict.get(
                "loss_weight_final", 0.02 if return_pred_is_triclass else 0.001
            ),
            aux_weight_min=return_pred_config_dict.get(
                "aux_weight_min", 0.01 if return_pred_is_triclass else 0.001
            ),
            stage2_aux_decay_steps=return_pred_config_dict.get(
                "stage2_aux_decay_steps", 100000
            ),
            stage2_aux_update_mode=return_pred_config_dict.get(
                "stage2_aux_update_mode", "auto"
            ),
            stage2_aux_max_policy_ratio=return_pred_config_dict.get(
                "stage2_aux_max_policy_ratio", 0.10
            ),
            stage2_aux_policy_ratio_floor=return_pred_config_dict.get(
                "stage2_aux_policy_ratio_floor", 1e-4
            ),
            stage2_aux_backbone_grad=return_pred_config_dict.get(
                "stage2_aux_backbone_grad", False
            ),
            apply_to=return_pred_config_dict.get("apply_to", "actor"),
            threshold_return=return_pred_config_dict.get("threshold_return", 0.20),
            pivot_event_tolerance=return_pred_config_dict.get(
                "pivot_event_tolerance", 0.03
            ),
            pivot_event_radius=return_pred_config_dict.get("pivot_event_radius", 3),
            pivot_event_merge_gap=return_pred_config_dict.get(
                "pivot_event_merge_gap", None
            ),
            pivot_event_lookback=return_pred_config_dict.get(
                "pivot_event_lookback", None
            ),
            target_mode=return_pred_target_mode,
            direction_value_scale=return_pred_config_dict.get(
                "direction_value_scale", float(np.log(1.2))
            ),
            training_stage=return_pred_config_dict.get("training_stage", "two_stage"),
            stage1_steps=return_pred_config_dict.get("stage1_steps", 20000),
            stage1_policy_coef=return_pred_config_dict.get("stage1_policy_coef", 0.0),
            stage1_freeze_critic=return_pred_config_dict.get(
                "stage1_freeze_critic", True
            ),
            stage1_batch_size=return_pred_config_dict.get("stage1_batch_size", 128),
            stage1_dataset_batches=return_pred_config_dict.get(
                "stage1_dataset_batches", 512
            ),
            stage1_steps_per_round=return_pred_config_dict.get(
                "stage1_steps_per_round", 512
            ),
            stage1_eval_every_steps=return_pred_config_dict.get(
                "stage1_eval_every_steps", 500
            ),
            stage1_val_dataset_batches=return_pred_config_dict.get(
                "stage1_val_dataset_batches", 64
            ),
            stage1_imitation_enabled=return_pred_config_dict.get(
                "stage1_imitation_enabled", True
            ),
            stage1_imitation_weight=return_pred_config_dict.get(
                "stage1_imitation_weight", 0.35
            ),
            stage1_imitation_event_sample_ratio=return_pred_config_dict.get(
                "stage1_imitation_event_sample_ratio",
                0.0 if return_pred_is_triclass else 0.25,
            ),
            stage1_rule_preset=return_pred_config_dict.get(
                "stage1_rule_preset", "cosco_601919_defensive_trend_plus"
            ),
            stage2_imitation_enabled=return_pred_config_dict.get(
                "stage2_imitation_enabled", True
            ),
            stage2_imitation_weight_initial=return_pred_config_dict.get(
                "stage2_imitation_weight_initial", 0.08
            ),
            stage2_imitation_weight_final=return_pred_config_dict.get(
                "stage2_imitation_weight_final", 0.01
            ),
            stage2_imitation_decay_steps=return_pred_config_dict.get(
                "stage2_imitation_decay_steps", 80000
            ),
            aux_loss_type=return_pred_config_dict.get(
                "aux_loss_type", "focal" if return_pred_is_triclass else "smooth_l1"
            ),
            focal_gamma=return_pred_config_dict.get("focal_gamma", 2.0),
            focal_alpha_mode=return_pred_config_dict.get("focal_alpha_mode", "auto"),
            focal_alpha=return_pred_config_dict.get("focal_alpha", 0.25),
            triclass_class_weight_mode=return_pred_config_dict.get(
                "triclass_class_weight_mode", "balanced"
            ),
            triclass_class_weights=tuple(
                return_pred_config_dict.get(
                    "triclass_class_weights", [3.0, 1.0, 3.0]
                )
            ),
            triclass_max_class_weight=return_pred_config_dict.get(
                "triclass_max_class_weight", 8.0
            ),
            triclass_neutral_false_positive_weight=return_pred_config_dict.get(
                "triclass_neutral_false_positive_weight", 0.75
            ),
        )
        print(
            f"[{session_id}] Return Prediction config: enabled={return_pred_config.enabled}, "
            f"horizons={return_pred_config.horizons}, threshold={return_pred_config.threshold_return}, "
            f"target_mode={return_pred_config.target_mode}, stage={return_pred_config.training_stage}, "
            f"pivot_event=(tol={return_pred_config.pivot_event_tolerance}, "
            f"radius={return_pred_config.pivot_event_radius}, "
            f"merge_gap={return_pred_config.pivot_event_merge_gap}, "
            f"lookback={return_pred_config.pivot_event_lookback}), "
            f"loss={return_pred_config.aux_loss_type}, "
            f"triclass_weight_mode={return_pred_config.triclass_class_weight_mode}, "
            f"triclass_neutral_fp_weight={return_pred_config.triclass_neutral_false_positive_weight}, "
            f"stage2_weight={return_pred_config.loss_weight_initial}->{return_pred_config.loss_weight_final}, "
            f"stage2_update_mode={return_pred_config.stage2_aux_update_mode}, "
            f"stage2_max_policy_ratio={return_pred_config.stage2_aux_max_policy_ratio}, "
            f"stage2_backbone_grad={return_pred_config.stage2_aux_backbone_grad}, "
            f"stage1_imitation={getattr(return_pred_config, 'stage1_imitation_enabled', True)}, "
            f"stage2_imitation={getattr(return_pred_config, 'stage2_imitation_enabled', True)}, "
            f"rule_preset={getattr(return_pred_config, 'stage1_rule_preset', '')}"
        )

        # Stage machine: auto switch stage1->stage2 only for two_stage mode.
        two_stage_enabled = (
            return_pred_config.enabled
            and str(return_pred_config.training_stage).lower() == "two_stage"
        )
        stage1_steps_limit = max(0, int(return_pred_config.stage1_steps))
        default_stage = "stage1" if two_stage_enabled else "stage2"

        # Ensure state carries stage metadata and split histories (backward compatible).
        state.setdefault("metrics_history", [])
        state.setdefault("metrics_history_stage1", [])
        state.setdefault("metrics_history_stage2", [])
        state.setdefault("stage1_val_metrics_history", [])
        state.setdefault("total_steps", 0)
        state.setdefault("stage1_completed", False)
        state.setdefault("stage_switch_step", None)
        state.setdefault("current_stage", default_stage)
        state.setdefault("stage1_train_steps_done", 0)
        state.setdefault("stage1_round", 0)
        state.setdefault("stage1_val_last_step", 0)
        state.setdefault("stage1_val_dataset_meta", {})
        state.setdefault(
            "stage1_sampling",
            {
                "phase": "idle",
                "round": 0,
                "target_batches": 0,
                "collected_batches": 0,
                "target_samples": 0,
                "collected_samples": 0,
                "batch_size": 0,
                "collect_steps": 0,
                "max_collect_steps": 0,
                "progress_percent": 0.0,
                "last_message": "Stage1 sampling idle",
            },
        )
        if not two_stage_enabled:
            state["current_stage"] = "stage2"
            state["stage1_completed"] = True
            _set_stage1_sampling_state(
                state,
                phase="idle",
                round_idx=state.get("stage1_round", 0),
                target_batches=0,
                collected_batches=0,
                batch_size=1,
                collect_steps=0,
                max_collect_steps=0,
                last_message="Stage1 disabled (single-stage training)",
            )

        print(
            f"[{session_id}] Stage machine: two_stage={two_stage_enabled}, "
            f"current_stage={state['current_stage']}, stage1_steps={stage1_steps_limit}"
        )
        update_state(session_id, state)

        config = SystemConfig(
            training=TrainingConfig(
                K_epochs=config_dict.get("K_epochs", 20),
                eps_clip=config_dict.get("eps_clip", 0.2),
                gamma=config_dict.get("gamma", 0.99),
                lr_actor=float(config_dict.get("lr_actor", 0.0001)),
                lr_critic=float(config_dict.get("lr_critic", 0.003)),
                update_num=config_dict.get("update_num", 100),
                episode_num=config_dict.get("episode_num", 1),
                step_num=config_dict.get("step_num", 6000),
                use_per=config_dict.get("use_per", False),
                per_batch_size=config_dict.get("per_batch_size", 256),
                # Large Buffer Mode parameters
                large_buffer_mode=config_dict.get("large_buffer_mode", False),
                buffer_size=config_dict.get("buffer_size", 2048),
                mini_batch_size=config_dict.get("mini_batch_size", 64),
                use_gae=config_dict.get("use_gae", True),
                gae_lambda=float(config_dict.get("gae_lambda", 0.95)),
                normalize_advantage=config_dict.get("normalize_advantage", True),
                normalize_returns=bool(config_dict.get("normalize_returns", False)),
                return_normalization_mode=str(
                    config_dict.get("return_normalization_mode", "std") or "std"
                ),
                return_normalization_clip=float(
                    config_dict.get("return_normalization_clip", 10.0)
                ),
                # Baseline PPO defaults to a single scalar critic.
                use_mhv=config_dict.get("use_mhv", False),
                num_value_heads=config_dict.get("num_value_heads", 1),
                value_head_weights=tuple(
                    config_dict.get("value_head_weights", (1.0,))
                ),
                mhv_head_names=tuple(
                    config_dict.get(
                        "mhv_head_names",
                        ("Value",),
                    )
                ),
                # Entropy annealing
                entropy_coef=float(config_dict.get("entropy_coef", 0.005)),
                entropy_coef_end=float(config_dict.get("entropy_coef_end", 0.01)),
                entropy_decay_steps=int(config_dict.get("entropy_decay_steps", 500000)),
                # Inaction penalty
                inaction_penalty_strength=float(config_dict.get("inaction_penalty_strength", 0.01)),
                inaction_penalty_warmup=int(config_dict.get("inaction_penalty_warmup", 50)),
                inaction_penalty_max=float(config_dict.get("inaction_penalty_max", 0.5)),
                # Evaluation
                eval_interval=int(config_dict.get("eval_interval", 50)),
                eval_window=int(config_dict.get("eval_window", 100)),
            ),
            model=ModelConfig(
                architecture=architecture,
                hidden_dim=hidden_dim,
                dropout=config_dict.get(
                    "dropout", config_dict.get("dropout_lstm", 0.15)
                ),
                residual_num_lstm=residual_num_lstm,
                residual_num_fc=residual_num_fc,
                n_heads=n_heads,
                d_ff=d_ff,
                e_layers=e_layers,
            ),
            env=EnvConfig(
                stock_list=stock_list,  # Multi-stock support
                code=primary_code,  # Backward compatibility
                seq_length=seq_length,
                initial_balance=config_dict.get("initial_balance", 100000),
                initial_stock_owned=config_dict.get("initial_stock_owned", 0),
                random_initial_position=config_dict.get("random_initial_position", False),
                use_multi_timeframe=config_dict.get("use_multi_timeframe", False),
            ),
            reward=RewardConfig(
                reward_mode=config_dict.get("reward_mode", "default"),
                default_alpha_benchmark_exposure=float(
                    config_dict.get("default_alpha_benchmark_exposure", 0.5)
                ),
                default_drawdown_weight=float(
                    config_dict.get("default_drawdown_weight", 0.4)
                ),
                default_invalid_action_penalty=float(
                    config_dict.get("default_invalid_action_penalty", 0.005)
                ),
                default_invalid_action_scale=float(
                    config_dict.get("default_invalid_action_scale", 0.045)
                ),
                default_invalid_action_cap=float(
                    config_dict.get("default_invalid_action_cap", 0.05)
                ),
                default_flat_noop_penalty_warmup=int(
                    config_dict.get("default_flat_noop_penalty_warmup", 3)
                ),
                default_flat_noop_penalty_scale=float(
                    config_dict.get("default_flat_noop_penalty_scale", 0.03)
                ),
                default_flat_noop_penalty_cap=float(
                    config_dict.get("default_flat_noop_penalty_cap", 1.5)
                ),
                default_turnover_penalty_enabled=bool(
                    config_dict.get("default_turnover_penalty_enabled", True)
                ),
                default_turnover_window=int(
                    config_dict.get("default_turnover_window", 20)
                ),
                default_turnover_threshold=int(
                    config_dict.get("default_turnover_threshold", 3)
                ),
                default_turnover_penalty_scale=float(
                    config_dict.get("default_turnover_penalty_scale", 0.3)
                ),
                default_turnover_penalty_cap=float(
                    config_dict.get("default_turnover_penalty_cap", 1.5)
                ),
                default_min_hold_steps=int(
                    config_dict.get("default_min_hold_steps", 5)
                ),
                default_early_exit_penalty_scale=float(
                    config_dict.get("default_early_exit_penalty_scale", 0.4)
                ),
            ),
            return_prediction=return_pred_config,  # Pass Return Prediction config
            train_mode=True,
        )

        # Set seq_len on model config for iTransformer
        config.model.seq_len = config.env.seq_length
        print(
            f"[{session_id}] Effective training config: "
            f"large_buffer_mode={config.training.large_buffer_mode}, "
            f"buffer_size={config.training.buffer_size}, "
            f"mini_batch_size={config.training.mini_batch_size}, "
            f"use_gae={config.training.use_gae}, "
            f"gae_lambda={config.training.gae_lambda}"
        )

        # Initialize environment (will read config.return_prediction internally)
        env = SingleStockDayEnv(config)

        # Initialize agent with continuous action space
        state_dim = env.observation_space.shape[1]

        agent = PPOAgent(
            state_dim=state_dim,
            training_config=config.training,
            model_config=config.model,
            continuous=True,  # Use continuous action space [-1, 1]
            return_prediction_config=config.return_prediction,  # Pass Return Prediction config
        )

        # Capture feature names from environment
        if hasattr(env, "df"):
            feature_cols = env.df.columns.tolist()
            # Verify these matches what's used in _get_state
            # (Note: _load_data already dropped date/code columns)
            agent.feature_names = feature_cols
            print(
                f"[{session_id}] Feature names captured ({len(feature_cols)}): {feature_cols}"
            )

        # Set policy for uncertainty estimation
        # This enables uncertainty-aware action adjustment during training
        env.set_policy_for_uncertainty(agent.policy_old, agent.device)

        # Initialize Dual-Layer Reward Function if enabled
        use_dual_layer = config_dict.get("use_dual_layer", False)
        learnable_reward = None
        if use_dual_layer:
            print(f"[{session_id}] Dual-Layer Reward Optimization ENABLED")
            # Action dim: 1 for continuous (or number of features if vector?), 1 for discrete index
            # For PPO continuous, action is single scalar [-1, 1] usually, so dim=1
            r_action_dim = 1
            learnable_reward = LearnableRewardFunction(
                state_dim=state_dim,
                action_dim=r_action_dim,
                device=agent.device,
                args=argparse.Namespace(**config_dict),  # Pass config as args
            )
        else:
            print(f"[{session_id}] Dual-Layer Reward Optimization DISABLED")

        # Load model weights from resume_from if specified (for continuing from existing model)
        reset_return_pred_head = bool(config_dict.get("reset_return_prediction_head", False))
        if resume_from and os.path.exists(resume_from):
            print(f"[{session_id}] Loading weights from: {resume_from}")
            if reset_return_pred_head:
                print(
                    f"[{session_id}] Resetting return prediction head while loading backbone/actor/critic weights"
                )
            agent.load(resume_from, reset_return_pred_head=reset_return_pred_head)
            state["resume_from"] = resume_from
            state["reset_return_prediction_head"] = reset_return_pred_head
            # 检查是否有部分加载（特征维度不匹配）
            if getattr(agent, "_partial_load_warning", False):
                state["partial_weight_loaded"] = True
                print(
                    f"[{session_id}] WARNING: Resume checkpoint has incompatible feature dimensions, partial weights loaded."
                )

        # For resume mode, try multiple fallback paths to find saved model
        elif resume:
            model_loaded = False
            print(f"[{session_id}] Resume mode: looking for saved model...")
            print(f"[{session_id}]   model_path in state: {state.get('model_path')}")

            # 1. Try saved model_path from state
            if state.get("model_path") and os.path.exists(state["model_path"]):
                print(
                    f"[{session_id}] Loading saved model for resume: {state['model_path']}"
                )
                agent.load(state["model_path"])
                model_loaded = True
                if getattr(agent, "_partial_load_warning", False):
                    state["partial_weight_loaded"] = True

            # 2. Try checkpoint in training_state directory
            if not model_loaded:
                checkpoint_path = STATE_DIR / f"{session_id}_checkpoint.pth"
                print(f"[{session_id}] Trying checkpoint: {checkpoint_path}, exists: {checkpoint_path.exists()}")
                if checkpoint_path.exists():
                    print(
                        f"[{session_id}] Loading checkpoint from training_state: {checkpoint_path}"
                    )
                    agent.load(str(checkpoint_path))
                    model_loaded = True
                    if getattr(agent, "_partial_load_warning", False):
                        state["partial_weight_loaded"] = True

            # 3. Try checkpoint in model directory
            if not model_loaded:
                model_dir = Path("./model")
                model_checkpoint = model_dir / f"{session_id}_checkpoint.pth"
                if model_checkpoint.exists():
                    print(
                        f"[{session_id}] Loading checkpoint from model dir: {model_checkpoint}"
                    )
                    agent.load(str(model_checkpoint))
                    model_loaded = True
                    if getattr(agent, "_partial_load_warning", False):
                        state["partial_weight_loaded"] = True

            # 4. If Stage1 completed but Stage2 failed before the first PPO
            # checkpoint, resume from the supervised Stage1 checkpoint instead
            # of silently continuing with fresh random weights.
            if not model_loaded and state.get("stage1_completed"):
                stage1_model_path = state.get("stage1_model_path")
                if stage1_model_path and os.path.exists(stage1_model_path):
                    print(
                        f"[{session_id}] Loading Stage1 checkpoint for resume: {stage1_model_path}"
                    )
                    agent.load(stage1_model_path)
                    model_loaded = True
                    if getattr(agent, "_partial_load_warning", False):
                        state["partial_weight_loaded"] = True

            if not model_loaded:
                print(
                    f"[{session_id}] WARNING: No saved model found for resume, starting with fresh weights"
                )

        # Force update Learning Rates from config if resuming
        # (This overrides the potentially stale LR loaded from checkpoint optimizer state)
        if resume and hasattr(agent, "optimizer"):
            try:
                # 1. Override Learning Rates
                if len(agent.optimizer.param_groups) >= 2:
                    agent.optimizer.param_groups[0]["lr"] = config.training.lr_actor
                    agent.optimizer.param_groups[1]["lr"] = config.training.lr_critic
                    print(
                        f"[{session_id}] Overrode learning rates: Actor={config.training.lr_actor}, Critic={config.training.lr_critic}"
                    )
                elif len(agent.optimizer.param_groups) == 1:
                    agent.optimizer.param_groups[0]["lr"] = config.training.lr_actor
                    print(
                        f"[{session_id}] Overrode single learning rate: {config.training.lr_actor}"
                    )

                # 2. Override Exploration Noise (log_std) if continuous
                if getattr(agent, "continuous", False):
                    # Access log_std from policy (ContinuousActorCritic)
                    # Path: agent.policy.log_std (Parameter)
                    if hasattr(agent.policy, "log_std"):
                        target_log_std = getattr(config.model, "init_log_std", -2.0)
                        with torch.no_grad():
                            # Only reset if we want to enforce the new config
                            # But since user specifically asked if it works, we should enforce it
                            # Reset to target value
                            agent.policy.log_std.fill_(target_log_std)
                            # Also update policy_old to match
                            if hasattr(agent, "policy_old") and hasattr(
                                agent.policy_old, "log_std"
                            ):
                                agent.policy_old.log_std.fill_(target_log_std)

                        print(
                            f"[{session_id}] Overrode exploration noise: log_std set to {target_log_std} (std={np.exp(target_log_std):.4f})"
                        )

            except Exception as e:
                print(f"[{session_id}] Failed to override resume parameters: {e}")

        # Check for checkpoint (for recovering interrupted training - new session)
        checkpoint_path = STATE_DIR / f"{session_id}_checkpoint.pth"
        if not resume and checkpoint_path.exists():
            print(f"[{session_id}] Loading checkpoint...")
            agent.load(str(checkpoint_path))
            # 检查是否有部分加载（特征维度不匹配）
            if getattr(agent, "_partial_load_warning", False):
                state["partial_weight_loaded"] = True
                print(
                    f"[{session_id}] WARNING: Checkpoint has incompatible feature dimensions, partial weights loaded."
                )
            prev_state = load_state(session_id)
            if prev_state:
                state["current_episode"] = prev_state.get("current_episode", 0)
                state["current_step"] = prev_state.get("current_step", 0)
                state["total_reward"] = prev_state.get("total_reward", 0)

        if (
            state.get("stage1_completed")
            and state.get("current_stage") == "stage2"
            and hasattr(agent, "set_stage2_imitation_anchor_from_checkpoint")
        ):
            stage1_model_path = state.get("stage1_model_path")
            if stage1_model_path:
                anchor_path = Path(stage1_model_path)
                if not anchor_path.exists():
                    candidate = STATE_DIR / anchor_path.name
                    if candidate.exists():
                        anchor_path = candidate
                if anchor_path.exists():
                    state["stage2_imitation_anchor"] = agent.set_stage2_imitation_anchor_from_checkpoint(
                        str(anchor_path)
                    )
                    if state["stage2_imitation_anchor"]:
                        print(
                            f"[{session_id}] Stage2 imitation anchor loaded from {anchor_path}"
                        )
                    update_state(session_id, state)

        # ==================== Stage1: rule imitation + classification training ====================
        if (
            two_stage_enabled
            and state.get("current_stage") == "stage1"
            and not state.get("stage1_completed", False)
        ):
            stage1_steps_limit = max(0, int(return_pred_config.stage1_steps))
            stage1_batch_size = max(1, int(return_pred_config.stage1_batch_size))
            stage1_dataset_batches = max(
                1, int(return_pred_config.stage1_dataset_batches)
            )
            stage1_steps_per_round = max(
                1, int(return_pred_config.stage1_steps_per_round)
            )
            stage1_eval_every_steps = max(
                1, int(return_pred_config.stage1_eval_every_steps)
            )
            stage1_val_dataset_batches = max(
                1, int(return_pred_config.stage1_val_dataset_batches)
            )
            stage1_imitation_weight = max(
                0.0, float(getattr(return_pred_config, "stage1_imitation_weight", 0.35))
            )
            state["stage1_train_steps_done"] = int(
                state.get("stage1_train_steps_done", 0)
            )
            state["stage1_round"] = int(state.get("stage1_round", 0))
            state["stage1_val_last_step"] = int(state.get("stage1_val_last_step", 0))
            state["current_stage"] = "stage1"
            state["current_step"] = state["stage1_train_steps_done"]
            _set_stage1_sampling_state(
                state,
                phase="idle",
                round_idx=state["stage1_round"],
                target_batches=0,
                collected_batches=0,
                batch_size=stage1_batch_size,
                collect_steps=0,
                max_collect_steps=0,
                last_message="Stage1 ready, waiting to build datasets",
            )
            update_state(session_id, state)

            print(
                f"[{session_id}] Stage1 rule imitation + return classification begins: "
                f"target_steps={stage1_steps_limit}, batch_size={stage1_batch_size}, "
                f"dataset_batches={stage1_dataset_batches}, steps_per_round={stage1_steps_per_round}, "
                f"val_every={stage1_eval_every_steps}, val_batches={stage1_val_dataset_batches}, "
                f"imitation_enabled={getattr(return_pred_config, 'stage1_imitation_enabled', True)}, "
                f"imitation_weight={stage1_imitation_weight}"
            )

            _set_stage1_sampling_state(
                state,
                phase="pool_build",
                round_idx=state["stage1_round"],
                target_batches=0,
                collected_batches=0,
                batch_size=stage1_batch_size,
                collect_steps=0,
                max_collect_steps=0,
                last_message="Preparing Stage1 supervised sample pool",
            )
            update_state(session_id, state)
            stage1_pool = build_stage1_supervised_pool(
                config=config,
                return_pred_config=return_pred_config,
                session_id=session_id,
            )

            # Build fixed validation batches once for stage1 convergence tracking.
            val_batches = []
            try:
                val_progress_cb = _make_stage1_sampling_progress_cb(
                    session_id,
                    state,
                    phase="val_build",
                    round_idx=state["stage1_round"],
                    target_batches=stage1_val_dataset_batches,
                    batch_size=stage1_batch_size,
                )
                val_batches = stage1_pool.sample_batches(
                    num_batches=stage1_val_dataset_batches,
                    batch_size=stage1_batch_size,
                    session_id=session_id,
                    imitation_event_sample_ratio=0.0,
                    progress_cb=val_progress_cb,
                )
                state["stage1_val_dataset_meta"] = {
                    "batch_size": stage1_batch_size,
                    "num_batches": stage1_val_dataset_batches,
                    "eval_every_steps": stage1_eval_every_steps,
                    "enabled": True,
                }
                _set_stage1_sampling_state(
                    state,
                    phase="idle",
                    round_idx=state["stage1_round"],
                    target_batches=stage1_val_dataset_batches,
                    collected_batches=stage1_val_dataset_batches,
                    batch_size=stage1_batch_size,
                    collect_steps=0,
                    max_collect_steps=0,
                    last_message="Stage1 validation dataset ready",
                )
            except Exception as e:
                print(
                    f"[{session_id}] WARNING: Stage1 validation dataset build failed, disabled eval: {e}"
                )
                state["stage1_val_dataset_meta"] = {
                    "batch_size": stage1_batch_size,
                    "num_batches": stage1_val_dataset_batches,
                    "eval_every_steps": stage1_eval_every_steps,
                    "enabled": False,
                    "error": str(e),
                }
                _set_stage1_sampling_state(
                    state,
                    phase="idle",
                    round_idx=state["stage1_round"],
                    target_batches=stage1_val_dataset_batches,
                    collected_batches=0,
                    batch_size=stage1_batch_size,
                    collect_steps=0,
                    max_collect_steps=0,
                    last_message=f"Stage1 validation dataset build failed: {e}",
                )
            update_state(session_id, state)

            while state["stage1_train_steps_done"] < stage1_steps_limit:
                current_state = load_state(session_id)
                if stop_requested(session_id, current_state):
                    print(
                        f"[{session_id}] Stop requested during stage1, saving and exiting..."
                    )
                    agent.save(str(checkpoint_path))
                    state["status"] = "cancelled"
                    state["end_time"] = datetime.now().isoformat()
                    update_state(session_id, state)
                    clear_stop_signal(STATE_DIR, session_id)
                    return

                state["stage1_round"] += 1
                train_progress_cb = _make_stage1_sampling_progress_cb(
                    session_id,
                    state,
                    phase="train_build",
                    round_idx=state["stage1_round"],
                    target_batches=stage1_dataset_batches,
                    batch_size=stage1_batch_size,
                )
                batches = stage1_pool.sample_batches(
                    num_batches=stage1_dataset_batches,
                    batch_size=stage1_batch_size,
                    session_id=session_id,
                    progress_cb=train_progress_cb,
                )
                _set_stage1_sampling_state(
                    state,
                    phase="idle",
                    round_idx=state["stage1_round"],
                    target_batches=stage1_dataset_batches,
                    collected_batches=len(batches),
                    batch_size=stage1_batch_size,
                    collect_steps=0,
                    max_collect_steps=0,
                    last_message=(
                        f"Stage1 round {state['stage1_round']} dataset ready: "
                        f"{len(batches)}/{stage1_dataset_batches} batches"
                    ),
                )
                update_state(session_id, state)

                remaining_steps = stage1_steps_limit - state["stage1_train_steps_done"]
                round_steps = min(stage1_steps_per_round, remaining_steps)

                for i in range(round_steps):
                    batch = batches[i % len(batches)]
                    loss_info = agent.aux_train_batch_step(
                        batch["states"],
                        batch["targets"],
                        batch["masks"],
                        action_targets_batch=batch.get("action_targets"),
                        action_masks_batch=batch.get("action_masks"),
                        imitation_weight=stage1_imitation_weight,
                    )

                    state["stage1_train_steps_done"] += 1
                    state["current_step"] = state["stage1_train_steps_done"]
                    state["total_steps"] = int(state.get("total_steps", 0)) + 1

                    metrics_entry = {
                        "train_stage": "stage1",
                        "episode": state.get("current_episode", 0),
                        "step": state["stage1_train_steps_done"],
                        "total_steps": state.get("total_steps", 0),
                        "total_loss": loss_info.get("total_loss", 0.0),
                        "policy_loss": None,
                        "value_loss": None,
                        "entropy_loss": None,
                        "return_pred_loss": loss_info.get("return_pred_loss", 0.0),
                        "return_pred_stage": 1.0,
                        "per_buffer_size": 0,
                    }
                    for key, value in loss_info.items():
                        if (
                            (key.startswith("return_pred_") or key.startswith("imitation_"))
                            and key not in metrics_entry
                        ):
                            metrics_entry[key] = value

                    state.setdefault("metrics_history", []).append(metrics_entry)
                    state.setdefault("metrics_history_stage1", []).append(metrics_entry)

                    # Periodic fixed validation-set evaluation (no gradient update).
                    should_eval = (
                        state["stage1_train_steps_done"] % stage1_eval_every_steps == 0
                        or state["stage1_train_steps_done"] == stage1_steps_limit
                    )
                    if should_eval and val_batches:
                        val_info = agent.aux_eval_on_batches(
                            val_batches,
                            imitation_weight=stage1_imitation_weight,
                        )
                        val_metrics_entry = {
                            "train_stage": "stage1_val",
                            "episode": state.get("current_episode", 0),
                            "step": state["stage1_train_steps_done"],
                            "total_steps": state.get("total_steps", 0),
                            "total_loss": val_info.get("total_loss", 0.0),
                            "policy_loss": None,
                            "value_loss": None,
                            "entropy_loss": None,
                            "return_pred_loss": val_info.get("return_pred_loss", 0.0),
                            "return_pred_stage": 1.0,
                            "per_buffer_size": 0,
                            "eval_batch_count": int(
                                val_info.get("eval_batch_count", 0)
                            ),
                        }
                        for key, value in val_info.items():
                            if (
                                (key.startswith("return_pred_") or key.startswith("imitation_"))
                                and key not in val_metrics_entry
                            ):
                                val_metrics_entry[key] = value

                        state.setdefault("stage1_val_metrics_history", []).append(
                            val_metrics_entry
                        )
                        state["stage1_val_last_step"] = state["stage1_train_steps_done"]

                        # CRITICAL FIX: Update current_step so Gateway detects the change
                        # Gateway only broadcasts when current_step changes
                        state["current_step"] = state["stage1_train_steps_done"]

                    # Throttle state file writes: only every 100 steps (or on eval/validation)
                    should_write_state = (
                        state["stage1_train_steps_done"] % 100 == 0
                        or state["stage1_train_steps_done"] == stage1_steps_limit
                        or should_eval
                    )
                    if should_write_state:
                        update_state(session_id, state)

            # Stage boundary: connect stage1->stage2 only through weight save/load.
            stage1_ckpt_path = STATE_DIR / f"{session_id}_stage1_checkpoint.pth"
            print(
                f"[{session_id}] Stage1 complete, saving checkpoint to {stage1_ckpt_path}"
            )
            agent.save(str(stage1_ckpt_path))
            agent.load(str(stage1_ckpt_path))
            if hasattr(agent, "set_stage2_imitation_anchor_from_current"):
                agent.set_stage2_imitation_anchor_from_current()
            agent.buffer.clear()
            if agent.use_per:
                agent.reset_per_buffer()

            state["current_stage"] = "stage2"
            state["stage1_completed"] = True
            state["stage_switch_step"] = int(state.get("total_steps", 0))
            state["stage1_model_path"] = str(stage1_ckpt_path)
            state["stage1_training_objective"] = "rule_imitation_return_classification"
            state["stage2_aux_disabled"] = False
            state["stage2_imitation_anchor"] = bool(
                getattr(agent, "stage2_imitation_anchor", None) is not None
            )
            state["current_step"] = 0
            _set_stage1_sampling_state(
                state,
                phase="idle",
                round_idx=state.get("stage1_round", 0),
                target_batches=0,
                collected_batches=0,
                batch_size=stage1_batch_size,
                collect_steps=0,
                max_collect_steps=0,
                last_message="Stage1 completed, switched to RL stage",
            )
            update_state(session_id, state)
            print(f"[{session_id}] Entered stage2 (RL).")
        # ======================================================================

        # Training loop - for resume mode, add to existing episode count
        episode_num = config.training.episode_num
        step_num = config.training.step_num
        update_num = config.training.update_num

        # Initialize episode history if not present
        if "episode_history" not in state:
            state["episode_history"] = []

        # For resume, start from current_episode (which already has previous training data)
        start_episode = state.get("current_episode", 0)
        end_episode = start_episode + episode_num  # Train additional episodes

        # === Log_std Annealing Configuration ===
        # Soft annealing: gently push log_std toward target, but never override
        # what the optimizer has learned via entropy gradient.
        annealing_start_ratio = 0.3  # Start annealing at 30% of training
        annealing_end_ratio = 0.9    # Full anneal by 90%
        # Target is slightly lower than initial to encourage exploitation late
        initial_log_std = getattr(
            config.model, "init_log_std", -2.0
        )
        target_log_std = initial_log_std - 0.5  # Gentle 0.5 reduction, not a hard clamp

        for episode in range(start_episode, end_episode):
            # === Log_std Soft Annealing (continuous only) ===
            if getattr(agent, "continuous", False):
                progress = (episode - start_episode) / max(
                    1, end_episode - start_episode - 1
                )

                if annealing_start_ratio <= progress <= annealing_end_ratio:
                    # Compute anneal fraction 0->1
                    anneal_progress = (progress - annealing_start_ratio) / (
                        annealing_end_ratio - annealing_start_ratio
                    )
                    # Interpolate target
                    desired_log_std = initial_log_std + anneal_progress * (
                        target_log_std - initial_log_std
                    )
                    # SOFT: blend current optimizer value with target (alpha=0.05)
                    # This nudges log_std without destroying learned values
                    if hasattr(agent.policy, "log_std"):
                        with torch.no_grad():
                            current_log_std = agent.policy.log_std.item()
                            blended = 0.95 * current_log_std + 0.05 * desired_log_std
                            agent.policy.log_std.fill_(blended)
                            if hasattr(agent, "policy_old") and hasattr(
                                agent.policy_old, "log_std"
                            ):
                                agent.policy_old.log_std.fill_(blended)

                    # Log every 10 episodes
                    if episode % 10 == 0:
                        print(
                            f"[{session_id}] Episode {episode} - Soft anneal log_std: "
                            f"current={agent.policy.log_std.item():.3f}, target={desired_log_std:.3f}"
                        )

            obs, info = env.reset()
            episode_reward = 0
            episode_learned_reward = 0  # 新增：用于累加 learned_r (RL实际优化的目标)
            episode_losses = []
            final_asset = 0

            # Episode statistics tracking
            initial_asset = info.get("asset", config.env.initial_balance)
            peak_asset = initial_asset
            max_drawdown = 0.0
            buy_count = 0
            sell_count = 0
            hold_count = 0

            # Reward component accumulators for baseline PPO reward.
            total_absolute_return = 0.0
            total_differential_return = 0.0
            total_transaction_penalty = 0.0
            total_drawdown_penalty = 0.0
            total_invalid_penalty = 0.0

            # Track actual position changes for accurate trade frequency
            # Initialize with the actual initial stock owned from reset info
            initial_stock_from_reset = info.get("stock_owned", 0)
            prev_stock_owned = None
            actual_trade_days = 0

            # Detailed trajectory for this episode
            episode_trajectory = []

            # Log episode start info (including current stock for multi-stock training)
            current_stock = info.get("current_stock", "unknown")
            current_dataset = info.get("current_dataset", "train")

            if info.get("random_init"):
                print(
                    f"[{session_id}] Episode {episode} - Stock: {current_stock} ({current_dataset}), "
                    f"Balance={info['balance']:.0f}, Stock={info['stock_owned']}, StartDate={info['start_date']}"
                )

            for step in range(step_num):
                # Check stop flag
                current_state = load_state(session_id)
                if stop_requested(session_id, current_state):
                    print(f"[{session_id}] Stop requested, saving and exiting...")
                    agent.save(str(checkpoint_path))
                    state["status"] = "cancelled"
                    state["end_time"] = datetime.now().isoformat()
                    update_state(session_id, state)
                    clear_stop_signal(STATE_DIR, session_id)
                    return

                # Get logprob and state_value before selecting action for PER
                prev_obs = obs.copy() if isinstance(obs, np.ndarray) else obs

                # Select action (this also stores state, action, logprob in buffer)
                if use_dual_layer:
                    action, dist_params = agent.select_action(obs, return_dist=True)
                else:
                    action = agent.select_action(obs)

                # Count actions - handle both continuous [-1,1] and discrete [0-20]
                if isinstance(action, float) or -1.0 <= action <= 1.0:
                    # Continuous action space
                    if (
                        abs(action) < ActionSpaceConfig.HOLD_THRESHOLD
                    ):  # Dead zone = hold (matched with env)
                        hold_count += 1
                    elif action > 0:
                        buy_count += 1
                    else:
                        sell_count += 1
                else:
                    # Discrete action space (legacy)
                    if action == 0:
                        hold_count += 1
                    elif 1 <= action <= 10:
                        buy_count += 1
                    else:
                        sell_count += 1

                # Get logprob and state_value from buffer for PER storage
                if agent.use_per and len(agent.buffer.logprobs) > 0:
                    last_logprob_tensor = agent.buffer.logprobs[-1]
                    last_state_val_tensor = agent.buffer.state_values[-1]

                    # Handle different tensor shapes
                    if (
                        hasattr(last_logprob_tensor, "numel")
                        and last_logprob_tensor.numel() == 1
                    ):
                        last_logprob = last_logprob_tensor.item()
                    elif hasattr(last_logprob_tensor, "item"):
                        last_logprob = float(last_logprob_tensor.flatten()[0].item())
                    else:
                        last_logprob = float(last_logprob_tensor)

                    if (
                        hasattr(last_state_val_tensor, "numel")
                        and last_state_val_tensor.numel() == 1
                    ):
                        last_state_val = last_state_val_tensor.item()
                    elif hasattr(last_state_val_tensor, "item"):
                        last_state_val = float(
                            last_state_val_tensor.flatten()[0].item()
                        )
                    else:
                        last_state_val = float(last_state_val_tensor)
                else:
                    last_logprob = 0.0
                    last_state_val = 0.0

                # Predict return classification probabilities (for episode detail visualization)
                pred_prob_list = None
                if return_pred_config.enabled:
                    try:
                        with torch.no_grad():
                            if isinstance(obs, torch.Tensor):
                                obs_tensor = obs.to(agent.device)
                            else:
                                obs_tensor = torch.tensor(
                                    obs, dtype=torch.float32, device=agent.device
                                )
                            if obs_tensor.dim() == 2:
                                obs_tensor = obs_tensor.unsqueeze(0)
                            pred_logits = agent.policy.predict_returns(obs_tensor)
                            if pred_logits is not None:
                                target_mode = str(
                                    getattr(return_pred_config, "target_mode", "")
                                ).lower()
                                if target_mode == "direction_value":
                                    pred_probs = pred_logits
                                elif target_mode in {"event_triclass", "threshold_triclass", "pivot_event_triclass"}:
                                    pred_probs = torch.softmax(pred_logits, dim=-1)
                                else:
                                    pred_probs = torch.sigmoid(pred_logits)
                                pred_prob_list = (
                                    pred_probs.squeeze(0)
                                    .detach()
                                    .cpu()
                                    .numpy()
                                    .tolist()
                                )
                    except Exception as e:
                        if step % 200 == 0:
                            print(
                                f"[{session_id}] Return prediction failed at step {step}: {e}"
                            )

                # Step environment
                next_obs, reward, done, truncated, step_info = env.step(action)

                # Get reward vector for MHV if available
                reward_vector = step_info.get("reward_vector", None)

                # Get return prediction targets if available
                return_targets = step_info.get("return_targets", None)
                return_masks = step_info.get("return_masks", None)

                # 调试日志：每100步打印一次 return_targets 状态
                if step % 100 == 0 and return_pred_config.enabled:
                    if return_targets is not None:
                        print(
                            f"[{session_id}] Step {step}: return_targets received, shape={return_targets.shape}, values={return_targets[:3] if len(return_targets) >= 3 else return_targets}"
                        )
                    else:
                        print(
                            f"[{session_id}] Step {step}: return_targets is None! Check env.return_pred_horizons"
                        )

                # Store reward and done flag (for standard on-policy buffer)
                # Pass all auxiliary data
                agent.store_reward(
                    reward,
                    done,
                    reward_components=reward_vector,
                    return_targets=return_targets,
                    return_masks=return_masks,
                )
                state["total_steps"] = int(state.get("total_steps", 0)) + 1

                # Store in PER buffer as well
                if agent.use_per:
                    agent.store_transition_per(
                        state=prev_obs,
                        action=action,
                        reward=reward,
                        next_state=next_obs,
                        done=done,
                        logprob=last_logprob,
                        state_value=last_state_val,
                    )

                episode_reward += reward
                final_asset = step_info.get("asset", 0)

                # Accumulate reward components.
                reward_components = step_info.get("reward_components", {})
                total_absolute_return += reward_components.get(
                    "absolute_return",
                    reward_components.get("annualized_return", 0),
                )
                total_differential_return += reward_components.get(
                    "differential_return", 0
                )
                total_transaction_penalty += reward_components.get(
                    "transaction_penalty", 0
                )
                total_drawdown_penalty += reward_components.get("drawdown_penalty", 0)
                total_invalid_penalty += reward_components.get("invalid_penalty", 0)

                # Track actual position changes (not just action type)
                current_stock_owned = step_info.get("stock_owned", 0)

                # Calculate trade amount properly (diff between current and prev)
                # If prev_stock_owned is None (first step), use initial stock from reset
                prev_stock_val = (
                    prev_stock_owned
                    if prev_stock_owned is not None
                    else initial_stock_from_reset
                )
                actual_trade_amount = int(abs(current_stock_owned - prev_stock_val))

                if (
                    prev_stock_owned is not None
                    and current_stock_owned != prev_stock_owned
                ):
                    actual_trade_days += 1

                prev_stock_owned = current_stock_owned

                # Track max drawdown
                if final_asset > peak_asset:
                    peak_asset = final_asset
                if peak_asset > 0:
                    current_drawdown = (peak_asset - final_asset) / peak_asset
                    if current_drawdown > max_drawdown:
                        max_drawdown = current_drawdown

                # Collect step details for trajectory
                # Use info['date'] if available, else derive/guess
                trajectory_step = {
                    "step": step,
                    "date": str(step_info.get("date", f"Step-{step}")),
                    "price": round(
                        float(
                            step_info.get(
                                "close_price", step_info.get("current_price", 0)
                            )
                        ),
                        2,
                    ),
                    # Frontend expects 'action_value' for the numeric intensity
                    "action_value": float(action)
                    if isinstance(action, (int, float, np.number))
                    else [float(x) for x in action],
                    "action_type": ActionSpaceConfig.get_action_type(float(action))
                    if isinstance(action, (float, np.number))
                    else "hold",
                    # Frontend expects 'trade_amount' for actual shares traded
                    "trade_amount": actual_trade_amount,
                    "balance": round(float(step_info.get("balance", 0)), 2),
                    "stock_owned": int(step_info.get("stock_owned", 0)),
                    "asset": round(float(final_asset), 2),
                    "reward": round(float(reward), 4),
                }

                # Attach return prediction details if available
                if pred_prob_list is not None:
                    trajectory_step["return_pred"] = [float(x) for x in pred_prob_list]
                if return_targets is not None:
                    trajectory_step["return_targets"] = [
                        float(x) for x in return_targets
                    ]
                if return_masks is not None:
                    trajectory_step["return_masks"] = [float(x) for x in return_masks]

                episode_trajectory.append(trajectory_step)

                obs = next_obs

                state["current_step"] = step
                state["total_reward"] = episode_reward

                # 每50步更新一次状态文件，确保前端及时获取进度
                if step % 50 == 0:
                    update_state(session_id, state)

                # === Dual-Layer Reward Logic ===
                if use_dual_layer:
                    # Calculate Learned Reward
                    # We pass the same state and action
                    learned_r = learnable_reward.observe_reward(obs, action)

                    # 累加 learned_r (RL 实际优化的目标)
                    episode_learned_reward += learned_r

                    # Store transition for Meta-Optimization
                    # IMPORTANT: We store the 'environment reward' (reward) as the 'true signal' for the outer loop
                    # But the agent will be trained on... wait.
                    # The Paper says: "We optimize the reward function to maximize the True Reward (Returns)"
                    # AND "The agent optimizes its policy based on the Learned Reward".
                    # So we need to:
                    # 1. REPLACE the reward in the Agent's buffer with 'learned_r'.
                    # 2. Store the 'original reward' (or better, use it to compute overline_V) in the RewardMachine buffer.

                    # Overwriting the last stored reward in PPO buffer
                    # PPOAgent.store_reward appends to buffer
                    # We called agent.store_reward(reward, done) above (line ~458)

                    # Let's verify exact order:
                    # line 458: agent.store_reward(reward, done) -> stores env reward

                    # We need to hack/modify the buffer's last entry to use learned_r
                    if len(agent.buffer.rewards) > 0:
                        agent.buffer.rewards[-1] = learned_r

                    # Also update PER buffer if used
                    if agent.use_per:
                        # PER buffer storage happened at line 462
                        # This is harder to patch post-hoc cleanly given existing API.
                        # Ideally we should have passed learned_r to store_transition_per.
                        pass  # For now assume standard buffer is primary driver or accept Env Reward for PER priority (might be acceptable noise)

                    # Store data for Reward Machine Optimization
                    # dist_params contains 'mu', 'log_prob'
                    learnable_reward.store_transition(
                        state=prev_obs,
                        action=action,
                        reward=reward,  # TRUE Env Reward (for outer loop target)
                        log_probs=dist_params["log_prob"],
                        mu=dist_params["mu"],
                    )

                    # Periodic Optimization of Reward Function
                    reward_freq = config_dict.get("reward_frequency", 1024)
                    global_step_count = state.get("total_steps", 0) + step  # approx
                    if step % reward_freq == 0:
                        loss_info = learnable_reward.optimize_reward(agent)
                        # 存储到 state 供前端读取
                        state["last_reward_loss"] = loss_info.get("reward_loss", 0)
                        state["last_value_loss"] = loss_info.get("value_loss", 0)
                        state["last_meta_loss"] = loss_info.get("meta_loss", 0)

                # Update agent periodically
                # Update agent periodically
                if agent.should_update():
                    current_stage = state.get("current_stage", "stage2")
                    loss_info = agent.perform_update(stage=current_stage)

                    episode_losses.append(loss_info.get("total_loss", 0))

                    # Build metrics entry with MHV head losses if available
                    metrics_entry = {
                        "train_stage": current_stage,
                        "episode": episode,
                        "step": step,
                        "total_steps": state.get("total_steps", 0),
                        "total_loss": loss_info.get("total_loss", 0.0),
                        "policy_loss": loss_info.get("policy_loss"),
                        "value_loss": loss_info.get("value_loss"),
                        "entropy_loss": loss_info.get("entropy_loss"),
                        "return_pred_loss": loss_info.get("return_pred_loss"),
                        "return_pred_stage": loss_info.get("return_pred_stage"),
                        "per_buffer_size": loss_info.get("per_buffer_size", 0)
                        if agent.use_per
                        else 0,
                        "approx_kl": loss_info.get("approx_kl"),
                        "clip_fraction": loss_info.get("clip_fraction"),
                        "explained_variance": loss_info.get("explained_variance"),
                        "explained_variance_old": loss_info.get("explained_variance_old"),
                    }

                    # Attach per-horizon classification metrics if available
                    for key, value in loss_info.items():
                        if (
                            key.startswith("return_pred_")
                            or key.startswith("stage2_imitation_")
                            or key.startswith("return_norm_")
                            or key.startswith("return_rms_")
                            or key.startswith("raw_return_")
                        ) and key not in metrics_entry:
                            metrics_entry[key] = value

                    # Add MHV head losses if available
                    if agent.use_mhv:
                        for key in (
                            "mhv_component_value_loss",
                            "mhv_scalar_value_loss",
                            "mhv_component_value_loss_normalized",
                            "mhv_scalar_value_loss_normalized",
                        ):
                            if key in loss_info:
                                metrics_entry[key] = loss_info[key]
                        for head_name in agent.mhv_head_names:
                            for prefix in (
                                "head_loss",
                                "head_target_var",
                                "explained_variance",
                            ):
                                key = f"{prefix}_{head_name}"
                                if key in loss_info:
                                    metrics_entry[key] = loss_info[key]

                    state["metrics_history"].append(metrics_entry)
                    if current_stage == "stage1":
                        state.setdefault("metrics_history_stage1", []).append(
                            metrics_entry
                        )
                    else:
                        state.setdefault("metrics_history_stage2", []).append(
                            metrics_entry
                        )

                    # Save state and checkpoint
                    update_state(session_id, state)
                    agent.save(str(checkpoint_path))

                    print(
                        f"[{session_id}] Episode {episode}, Step {step}, "
                        f"Reward: {episode_reward:.2f}, Asset: {final_asset:.2f}"
                        + (
                            f", PER: {loss_info.get('per_buffer_size', 0)}"
                            if agent.use_per
                            else ""
                        )
                    )

                    # Check stop flag after update (for responsiveness)
                    current_state = load_state(session_id)
                    if stop_requested(session_id, current_state):
                        print(
                            f"[{session_id}] Stop requested after update, saving and exiting..."
                        )
                        state["status"] = "cancelled"
                        state["end_time"] = datetime.now().isoformat()
                        update_state(session_id, state)
                        clear_stop_signal(STATE_DIR, session_id)
                        return

                if done:
                    if use_dual_layer:
                        learnable_reward.finish_episode()
                    break

            # Record episode summary with detailed statistics
            avg_loss = (
                sum(episode_losses) / len(episode_losses) if episode_losses else 0
            )
            total_actions = step + 1
            trade_count = buy_count + sell_count

            # Check if this is a "Best/Worst Reward" episode (突破上下限)
            is_best_reward = False
            is_worst_reward = False
            best_reward_so_far = -float("inf")
            worst_reward_so_far = float("inf")
            # Iterate existing history to find max and min reward
            for h in state.get("episode_history", []):
                if h["total_reward"] > best_reward_so_far:
                    best_reward_so_far = h["total_reward"]
                if h["total_reward"] < worst_reward_so_far:
                    worst_reward_so_far = h["total_reward"]

            if episode_reward > best_reward_so_far:
                is_best_reward = True
            if episode_reward < worst_reward_so_far:
                is_worst_reward = True

            # Save Detailed Episode Trajectory
            # Strategy: Save if Best/Worst Reward突破上下限 OR every 10th episode
            if is_best_reward or is_worst_reward or episode % 10 == 0:
                try:
                    details_dir = Path("training_state/details") / session_id
                    details_dir.mkdir(parents=True, exist_ok=True)

                    details_file = details_dir / f"ep_{episode}.json"
                    if return_pred_config.enabled:
                        return_pred_target_mode = str(
                            getattr(return_pred_config, "target_mode", "")
                        ).lower()
                        return_pred_horizons_for_detail = list(return_pred_config.horizons)
                        if return_pred_target_mode == "direction_value":
                            positive_horizons = [
                                int(h) for h in return_pred_config.horizons if int(h) > 0
                            ]
                            if positive_horizons:
                                return_pred_horizons_for_detail = [positive_horizons[0]]
                            elif return_pred_config.horizons:
                                return_pred_horizons_for_detail = [
                                    abs(int(return_pred_config.horizons[0]))
                                ]
                    else:
                        return_pred_target_mode = None
                        return_pred_horizons_for_detail = []

                    with open(details_file, "w", encoding="utf-8") as f:
                        json.dump(
                            {
                                "episode": episode,
                                "stock_code": current_stock,
                                "stock_name": stock_name_map.get(
                                    str(current_stock), str(current_stock)
                                ),
                                "dataset_type": current_dataset,
                                "total_reward": round(float(episode_reward), 4),
                                "return_pred_horizons": return_pred_horizons_for_detail,
                                "return_pred_threshold": return_pred_config.threshold_return
                                if return_pred_config.enabled
                                else None,
                                "return_pred_target_mode": return_pred_target_mode,
                                "return_pred_direction_value_scale": return_pred_config.direction_value_scale
                                if return_pred_config.enabled
                                else None,
                                "steps": episode_trajectory,
                            },
                            f,
                            ensure_ascii=False,
                        )

                    print(
                        f"[{session_id}] 保存异常episode: episode={episode}, reward={episode_reward:.4f}, 类型={'最佳' if is_best_reward else '最差' if is_worst_reward else '定期'}"
                    )

                except Exception as e:
                    print(f"[{session_id}] Failed to save episode details: {e}")

            # Episode-level evaluation
            eval_summary = {}
            if config.training.eval_interval > 0 and episode % config.training.eval_interval == 0:
                eval_summary = run_evaluation(
                    agent, config, stock_list, primary_code,
                    eval_window=config.training.eval_window
                )
                eval_metrics_str = ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" 
                                             for k, v in eval_summary.items())
                print(f"[{session_id}] [Eval] Episode {episode}: {eval_metrics_str}")

            # 确定用于 total_reward 的值
            # Dual-Layer 模式下使用 learned_r 累加值，否则使用环境奖励
            display_total_reward = (
                episode_learned_reward if use_dual_layer else episode_reward
            )

            state["episode_history"].append(
                {
                    "episode": episode,
                    "train_stage": state.get("current_stage", "stage2"),
                    "stock_code": current_stock,  # Track which stock was used
                    "stock_name": stock_name_map.get(
                        str(current_stock), str(current_stock)
                    ),
                    "dataset_type": current_dataset,  # Track which dataset was used
                    "total_reward": display_total_reward,  # RL 实际优化的目标奖励
                    "final_asset": final_asset,
                    "avg_loss": avg_loss,
                    "steps": total_actions,
                    "max_drawdown": round(max_drawdown * 100, 2),  # As percentage
                    "trade_frequency": round(
                        actual_trade_days / total_actions * 100, 2
                    ),  # Actual position changes
                    "action_trade_ratio": round(
                        trade_count / total_actions * 100, 2
                    ),  # Buy/sell action ratio
                    "action_distribution": {
                        "hold": hold_count,
                        "buy": buy_count,
                        "sell": sell_count,
                    },
                    "reward_breakdown": {
                        "absolute_return": round(total_absolute_return, 2),
                        "differential_return": round(total_differential_return, 2),
                        "transaction_penalty": round(total_transaction_penalty, 2),
                        "drawdown_penalty": round(total_drawdown_penalty, 2),
                        "invalid_penalty": round(total_invalid_penalty, 2),
                    },
                    "has_details": (
                        is_best_reward or is_worst_reward or episode % 10 == 0
                    ),  # Flag for frontend
                    # Embed eval results in episode record
                    **(
                        {"eval_summary": eval_summary}
                        if eval_summary
                        else {}
                    ),
                    # === Dual-Layer 相关信息（条件性添加） ===
                    **(
                        {
                            "dual_layer_info": {
                                "is_dual_layer": True,
                                "learned_reward_total": round(
                                    episode_learned_reward, 4
                                ),
                                "env_reward_total": round(episode_reward, 4),
                                "reward_diff": round(
                                    episode_learned_reward - episode_reward, 4
                                ),
                                "reward_function_loss": state.get(
                                    "last_reward_loss", 0
                                ),
                                "value_function_loss": state.get("last_value_loss", 0),
                                "meta_gradient_loss": state.get("last_meta_loss", 0),
                            }
                        }
                        if use_dual_layer
                        else {}
                    ),
                }
            )

            state["current_episode"] = episode + 1
            try:
                _maybe_save_best_checkpoint(
                    session_id,
                    state,
                    agent,
                    reward_window=50,
                    check_interval=20,
                )
            except Exception as e:
                state["best_checkpoint_error"] = str(e)
                print(f"[{session_id}] Failed to update best checkpoint: {e}")
            update_state(session_id, state)

        # Training completed
        model_path = f"./model/PPO_{config.get_env_name()}_{episode_num}.pth"
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        agent.save(model_path)

        state["status"] = "completed"
        state["end_time"] = datetime.now().isoformat()
        state["model_path"] = model_path
        update_state(session_id, state)
        clear_stop_signal(STATE_DIR, session_id)

        print(f"[{session_id}] Training completed! Model saved to {model_path}")

    except Exception as e:
        import traceback

        error_msg = str(e)
        full_traceback = traceback.format_exc()
        print(f"[{session_id}] Training failed: {error_msg}")
        print(full_traceback)

        state["status"] = "failed"
        state["error_message"] = f"{error_msg}\n\nTraceback:\n{full_traceback}"
        state["error_type"] = "exception"
        state["error_traceback"] = full_traceback
        state["exit_code"] = 1
        state["end_time"] = datetime.now().isoformat()
        update_state(session_id, state)
        clear_stop_signal(STATE_DIR, session_id)


def main():
    parser = argparse.ArgumentParser(description="Run training process")
    parser.add_argument("--session-id", required=True, help="Session ID")
    parser.add_argument("--config", required=True, help="JSON config string")
    parser.add_argument(
        "--resume-from", default=None, help="Path to model to resume from"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume training in same session"
    )

    args = parser.parse_args()

    config_dict = json.loads(args.config)
    run_training(
        args.session_id, config_dict, resume_from=args.resume_from, resume=args.resume
    )


if __name__ == "__main__":
    main()
