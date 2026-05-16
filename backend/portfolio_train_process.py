"""
Standalone portfolio training script that runs as a separate process.

This allows portfolio training to continue even if the web server restarts.
Similar to train_process.py but for portfolio training.
"""

import os
import sys
import json
import time
import random
import argparse
import numpy as np
from typing import Any, Dict, Optional
from datetime import datetime
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.config import SystemConfig, PortfolioConfig
from portfolio.state_io import (
    atomic_write_json,
    read_json_with_retry,
    clear_stop_signal,
    is_stop_requested,
    get_state_dir,
    load_state,
    save_state,
    METRICS_KEYS,
    append_metrics_jsonl,
    read_metrics_jsonl,
    write_metrics_jsonl,
    count_metrics_jsonl,
    load_state_with_metrics,
)
from portfolio.env_portfolio import PortfolioEnv
from portfolio.networks import PortfolioActorCritic
from training.normalization import RunningMeanStd, normalize_returns_for_value_loss
import torch
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim


STATE_DIR = get_state_dir()

# Track how many metrics entries have been written to sidecar files,
# so we only append new entries on each update_state() call.
_metrics_written_count: dict = {}


def set_seed(seed: int = 42):
    """设置全局随机种子，确保实验可复现 (P2-9)"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    # 确保 CUDA 卷积确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_daily_return_stats(portfolio_values):
    """Compute compact per-step return stats for one episode."""
    returns = []
    for prev, curr in zip(portfolio_values[:-1], portfolio_values[1:]):
        prev = float(prev or 0)
        curr = float(curr or 0)
        if prev > 0 and np.isfinite(prev) and np.isfinite(curr):
            returns.append((curr / prev) - 1.0)

    if not returns:
        return {
            'count': 0,
            'mean': 0.0,
            'median': 0.0,
            'std': 0.0,
            'min': 0.0,
            'max': 0.0,
            'win_rate': 0.0,
            'histogram': {
                'labels': [],
                'counts': [],
                'bin_edges_pct': [],
                'overflow_low': 0,
                'overflow_high': 0,
            },
        }

    arr = np.asarray(returns, dtype=np.float64)
    pct = arr * 100.0
    # Fixed bins make episodes comparable and avoid reward-scale leakage.
    edges = np.array([-10, -5, -3, -2, -1, -0.5, 0, 0.5, 1, 2, 3, 5, 10], dtype=np.float64)
    middle_counts, _ = np.histogram(pct, bins=edges)
    low_count = int(np.sum(pct < edges[0]))
    high_count = int(np.sum(pct >= edges[-1]))
    labels = [f"<{edges[0]:.0f}%"]
    labels.extend([
        f"{edges[i]:g}%~{edges[i + 1]:g}%"
        for i in range(len(edges) - 1)
    ])
    labels.append(f">={edges[-1]:.0f}%")
    counts = [low_count] + [int(v) for v in middle_counts.tolist()] + [high_count]

    return {
        'count': int(arr.size),
        'mean': float(np.mean(arr)),
        'median': float(np.median(arr)),
        'std': float(np.std(arr)),
        'min': float(np.min(arr)),
        'max': float(np.max(arr)),
        'win_rate': float(np.mean(arr > 0)),
        'histogram': {
            'labels': labels,
            'counts': counts,
            'bin_edges_pct': edges.tolist(),
            'overflow_low': low_count,
            'overflow_high': high_count,
        },
    }


def _portfolio_training_hyperparams(config_dict: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "update_epochs": int(config_dict.get("update_epochs", 10)),
        "ppo_mini_batch_size": int(config_dict.get("ppo_mini_batch_size", 64)),
        "dirichlet_conc_start": float(config_dict.get("dirichlet_conc_start", 5.0)),
        "dirichlet_conc_end": float(config_dict.get("dirichlet_conc_end", 20.0)),
    }


def update_state(session_id: str, state: dict):
    """Update training state file, preserving stop_requested flag.

    Metrics lists are appended to JSONL sidecar files; only metadata
    (status, step, config, etc.) goes into the main JSON file.
    """
    global _metrics_written_count
    STATE_DIR.mkdir(exist_ok=True)
    state_file = STATE_DIR / f"{session_id}.json"

    # Preserve stop_requested flag from existing state (metadata-only read)
    existing_state = read_json_with_retry(state_file, retries=2, delay_ms=20, context=session_id)
    if (
        existing_state
        and existing_state.get('stop_requested')
        and state.get('stop_requested') is not False
    ):
        state['stop_requested'] = True

    state['last_updated'] = datetime.now().isoformat()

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


def stop_requested(session_id: str, current_state: dict = None) -> bool:
    """Unified stop check: stop-signal file OR state flag."""
    if is_stop_requested(STATE_DIR, session_id):
        return True
    return bool(current_state and current_state.get('stop_requested'))


def run_training(session_id: str, config_dict: dict, resume: bool = False):
    """
    Run portfolio training in this process.

    Args:
        session_id: Unique session identifier
        config_dict: Configuration dictionary
        resume: If True, resume training in same session (append data)
    """
    print(f"[{session_id}] Starting portfolio training process...")
    seed = config_dict.get('seed')
    if seed is None:
        seed = random.SystemRandom().randint(0, 2**31 - 1)
    config_dict['seed'] = int(seed)
    portfolio_defaults = PortfolioConfig()
    if config_dict.get('weight_differential') is None:
        config_dict['weight_differential'] = portfolio_defaults.weight_differential
    if config_dict.get('weight_concentration') is None:
        config_dict['weight_concentration'] = portfolio_defaults.weight_concentration
    if config_dict.get('weight_turnover') is None:
        config_dict['weight_turnover'] = portfolio_defaults.weight_turnover
    if config_dict.get('turnover_tolerance') is None:
        config_dict['turnover_tolerance'] = portfolio_defaults.turnover_tolerance
    if config_dict.get('turnover_penalty_scale') is None:
        config_dict['turnover_penalty_scale'] = portfolio_defaults.turnover_penalty_scale
    if config_dict.get('execution_price_type') not in {'next_open', 'next_close'}:
        config_dict['execution_price_type'] = portfolio_defaults.execution_price_type
    set_seed(seed)
    print(f"[{session_id}] Random seed set to {seed}")

    # Clear stale stop signal at process bootstrap.
    clear_stop_signal(STATE_DIR, session_id)

    # For resume mode, load existing state first
    if resume:
        existing_state = load_state_with_metrics(STATE_DIR, session_id, include_metrics=True)
        if existing_state:
            print(f"[{session_id}] Resuming existing session, appending data...")
            state = existing_state
            state['status'] = 'running'
            state['pid'] = os.getpid()
            state['error_message'] = None
            # 修复：恢复训练时保留状态文件中保存的关键配置
            if "config" in existing_state and existing_state["config"]:
                preserved_keys = ["num_episodes", "num_steps_per_episode"]  # 需要从旧状态保留的配置键
                for key in preserved_keys:
                    if key in existing_state["config"]:
                        config_dict[key] = existing_state["config"][key]
            state['config'] = config_dict
            # Clear stop_requested flag when resuming (CRITICAL: must clear both .stop file and state flag)
            state['stop_requested'] = False
            # Keep existing metrics_history, episode_history, etc.
            # Initialize written count to avoid re-appending existing metrics
            for key in METRICS_KEYS:
                _metrics_written_count[key] = len(state.get(key, []))
        else:
            print(f"[{session_id}] No existing state found, starting fresh...")
            resume = False  # Fall back to new session

    if not resume:
        # Initialize fresh state
        state = {
            'session_id': session_id,
            'status': 'running',
            'pid': os.getpid(),
            'start_time': datetime.now().isoformat(),
            'episode': 0,
            'total_episodes': config_dict.get('num_episodes', 1000),
            'current_reward': 0,
            'best_reward': -1e10,
            'curriculum_phase': 'A',
            'portfolio_value': 0,
            'portfolio_return': 0,
            'cash_ratio': 0,
            'config': config_dict,
            'metrics_history': [],
            'episode_history': []  # 新增: 记录每个episode的统计信息
        }

    update_state(session_id, state)

    try:
        # Build config
        stock_pool = [(s['code'], s.get('dataset', 'raw')) for s in config_dict.get('stock_pool', [])]

        # Create SystemConfig
        config = SystemConfig()
        config.portfolio.stock_pool = stock_pool
        config.portfolio.min_stocks = config_dict.get('min_stocks', 0)
        config.portfolio.max_stocks = len(stock_pool)
        config.portfolio.max_stocks_upper_bound = max(
            int(config_dict.get('max_stocks_upper_bound', 64) or 64),
            len(stock_pool)
        )
        config.portfolio.initial_cash = config_dict.get('initial_cash', 100000.0)
        config.portfolio.execution_price_type = config_dict.get('execution_price_type', config.portfolio.execution_price_type)
        config.portfolio.rebalance_threshold = float(config_dict.get('rebalance_threshold', config.portfolio.rebalance_threshold))
        config.portfolio.max_rebalance_l1_change = float(config_dict.get('max_rebalance_l1_change', config.portfolio.max_rebalance_l1_change))
        config.portfolio.cash_buffer = float(config_dict.get('cash_buffer', config.portfolio.cash_buffer))
        config.portfolio.use_curriculum = config_dict.get('use_curriculum', True)
        config.portfolio.variable_context = config_dict.get('variable_context', False)
        config.portfolio.weight_differential = float(config_dict.get('weight_differential', config.portfolio.weight_differential))
        config.portfolio.weight_concentration = float(config_dict.get('weight_concentration', config.portfolio.weight_concentration))
        config.portfolio.weight_turnover = float(config_dict.get('weight_turnover', config.portfolio.weight_turnover))
        config.portfolio.turnover_tolerance = float(config_dict.get('turnover_tolerance', config.portfolio.turnover_tolerance))
        config.portfolio.turnover_penalty_scale = float(config_dict.get('turnover_penalty_scale', config.portfolio.turnover_penalty_scale))
        config.portfolio.weight_uncertainty = float(config_dict.get('weight_uncertainty', 0.1))
        config.portfolio.uncertainty_threshold = float(config_dict.get('uncertainty_threshold', 0.5))
        config.model.hidden_dim = config_dict.get('hidden_dim', 256)
        config.model.dropout = config_dict.get('dropout', 0.2)

        # Device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[{session_id}] Using device: {device}")

        # Initialize environment
        print(f"[{session_id}] Initializing PortfolioEnv...")
        env = PortfolioEnv(config)

        # Initialize policy network
        # 维度计算：
        # - _get_num_features() 返回基础特征数（OHLCV + 技术指标）
        # - env._build_state() 添加 2个账户特征
        # - 所以总维度 = 基础特征 + 2
        state_dim = env._get_num_features() + 2
        policy = PortfolioActorCritic(
            state_dim=state_dim,
            max_stocks=config.portfolio.max_stocks_upper_bound,
            action_dim=len(stock_pool),
            hidden_dim=config.model.hidden_dim,
            n_attention_heads=config.portfolio.n_attention_heads,
            n_attention_layers=config.portfolio.n_attention_layers,
            dropout=config.model.dropout
        ).to(device)

        # Optimizer
        optimizer = optim.Adam([
            {'params': policy.backbone.parameters(), 'lr': 0.00001},
            {'params': policy.cross_attention.parameters(), 'lr': 0.0001},
            {'params': policy.actor_weight_head.parameters(), 'lr': 0.0001},
            {'params': policy.cash_logit.parameters(), 'lr': 0.0001},
            {'params': policy.critic_value_head.parameters(), 'lr': 0.0001}
        ])

        # Training parameters
        num_episodes = config_dict.get('num_episodes', 1000)
        num_steps_per_episode = config_dict.get('num_steps_per_episode', 1000)
        gamma = 0.99
        gae_lambda = 0.95
        hyperparams = _portfolio_training_hyperparams(config_dict)
        update_epochs = hyperparams["update_epochs"]
        ppo_mini_batch_size = hyperparams["ppo_mini_batch_size"]  # (P1-3) Mini-batch 大小
        dirichlet_conc_start = hyperparams["dirichlet_conc_start"]   # (P0-3) Dirichlet 初始浓度（高探索）
        dirichlet_conc_end = hyperparams["dirichlet_conc_end"]    # (P0-3) Dirichlet 终止浓度（低探索）
        normalize_returns = bool(config_dict.get("normalize_returns", False))
        return_normalization_mode = str(config_dict.get("return_normalization_mode", "std") or "std").lower()
        return_normalization_clip = float(config_dict.get("return_normalization_clip", 10.0))
        return_rms = RunningMeanStd()
        return_rms.load_state_dict(state.get("return_rms_state"))
        state["return_rms_state"] = return_rms.state_dict()
        state["return_norm_enabled"] = normalize_returns
        state["return_normalization_mode"] = return_normalization_mode
        state["return_normalization_clip"] = return_normalization_clip

        print(f"[{session_id}] Training config: episodes={num_episodes}, steps_per_episode={num_steps_per_episode}")

        # Training state
        best_reward = state.get('best_reward', -1e10)
        checkpoint_path = STATE_DIR / f"{session_id}_checkpoint.pth"

        # Handle resume mode: load checkpoint and restore state
        if resume:
            print(f"[{session_id}] Resume mode: trying to restore checkpoint...")

            # 1. Try checkpoint in state directory
            if checkpoint_path.exists():
                print(f"[{session_id}] Loading checkpoint from state dir: {checkpoint_path}")
                policy.load_checkpoint(str(checkpoint_path))
                if getattr(policy, '_partial_load_warning', False):
                    state['partial_weight_loaded'] = True
                model_loaded = True
            else:
                model_loaded = False

            # 2. Try checkpoint in model directory
            if not model_loaded:
                model_dir = Path("./model/portfolio")
                model_checkpoint = model_dir / f"{session_id}_checkpoint.pth"
                if model_checkpoint.exists():
                    print(f"[{session_id}] Loading checkpoint from model dir: {model_checkpoint}")
                    policy.load_checkpoint(str(model_checkpoint))
                    if getattr(policy, '_partial_load_warning', False):
                        state['partial_weight_loaded'] = True
                    model_loaded = True

            if not model_loaded:
                print(f"[{session_id}] WARNING: No saved model found for resume, starting with fresh weights")

            # 3. Restore curriculum phase from state
            if state.get('curriculum_phase') == 'B':
                print(f"[{session_id}] Restoring curriculum Phase B...")
                policy.unfreeze_backbone()

            # 4. Override Learning Rates from config (overrides stale LR from checkpoint)
            base_lr = 0.00001
            head_lr = 0.0001
            # (P2-10) 安全地访问 param_groups，添加边界检查
            num_param_groups = len(optimizer.param_groups)
            if num_param_groups >= 1:
                optimizer.param_groups[0]['lr'] = base_lr  # backbone
            if num_param_groups >= 2:
                optimizer.param_groups[1]['lr'] = head_lr  # cross_attention
            if num_param_groups >= 3:
                optimizer.param_groups[2]['lr'] = head_lr  # actor_weight_head
            if num_param_groups >= 4:
                optimizer.param_groups[3]['lr'] = head_lr  # cash_logit
            if num_param_groups >= 5:
                optimizer.param_groups[4]['lr'] = head_lr  # critic_value_head
            print(f"[{session_id}] Overrode learning rates (param_groups={num_param_groups}): base={base_lr}, head={head_lr}")

            # Restore start episode
            start_episode = state.get('episode', 0)
            print(f"[{session_id}] Resuming from episode {start_episode}")
        else:
            start_episode = 0
            model_loaded = False

        print(f"[{session_id}] Starting training for {num_episodes} episodes...")

        for episode in range(start_episode, num_episodes):
            # Check stop flag
            current_state = load_state(session_id)
            if stop_requested(session_id, current_state):
                print(f"[{session_id}] Stop requested, saving and exiting...")
                policy.save_checkpoint(str(checkpoint_path))
                state['status'] = 'cancelled'
                state['end_time'] = datetime.now().isoformat()
                update_state(session_id, state)
                clear_stop_signal(STATE_DIR, session_id)
                return

            # Check curriculum phase transition
            if (state.get('curriculum_phase') == 'A' and
                episode >= config.portfolio.curriculum_phase_a_episodes):
                print(f"[{session_id}] Transitioning to Curriculum Phase B...")
                policy.unfreeze_backbone()
                state['curriculum_phase'] = 'B'

                # Reduce learning rate
                for param_group in optimizer.param_groups:
                    param_group['lr'] *= config.portfolio.curriculum_phase_b_lr_factor

            # (P0-3) 计算 Dirichlet 浓度参数（退火：从高探索到低探索）
            progress = episode / max(num_episodes - 1, 1)
            dirichlet_concentration = dirichlet_conc_start + (dirichlet_conc_end - dirichlet_conc_start) * progress

            # ========== Episode Start ==========
            print(f"[{session_id}] Episode {episode + 1}/{num_episodes} started | Phase {state.get('curriculum_phase', 'A')} | Initial cash: {config.portfolio.initial_cash:.2f}")

            # Collect episode
            states = []
            actions = []
            rewards = []
            reward_vectors = []
            log_probs = []
            values = []
            dones = []

            state_env, info = env.reset()
            episode_reward = 0
            episode_length = 0
            portfolio_value = config.portfolio.initial_cash
            portfolio_return = 0
            cash_ratio = 1.0

            # Collect reward components across steps
            episode_reward_components = {
                'absolute_return': 0.0,
                'alpha_return': 0.0,
                'transaction_penalty': 0.0,
                'drawdown_penalty': 0.0,
            }
            # Track drawdown directly from equity curve to avoid reward-window artifacts.
            episode_peak_value = float(config.portfolio.initial_cash)
            episode_max_drawdown = 0.0
            episode_trade_count = 0  # Count of significant rebalance steps
            episode_actual_trade_count = 0  # Count of steps with executed share changes
            episode_turnover_sum = 0.0
            episode_l1_weight_change_sum = 0.0

            # Collect step-by-step holdings for episode details
            episode_steps = []  # List of step-level portfolio details

            # Get initial holdings after reset
            initial_holdings = info.get('positions', {}) if info else {}
            print(f"[{session_id}] Initial holdings: {initial_holdings}")

            for step in range(num_steps_per_episode):  # max steps per episode
                # Check stop flag during episode
                if step % 10 == 0:
                    current_state = load_state(session_id)
                    if stop_requested(session_id, current_state):
                        break

                # Convert to tensor
                state_tensor = torch.FloatTensor(state_env).unsqueeze(0).to(device)

                # Get action
                with torch.no_grad():
                    weight_logits, critic_values, _, _ = policy(state_tensor)
                    value = critic_values.mean()

                # (P0-2, P0-3) 使用 Dirichlet 分布进行组合权重采样与探索
                # Dirichlet 浓度参数 = softmax(logits) * concentration_scale
                concentration = F.softmax(weight_logits, dim=-1) * dirichlet_concentration
                concentration = concentration.clamp(min=1e-3)  # 确保 > 0
                dist = torch.distributions.Dirichlet(concentration)
                action = dist.sample()  # 采样获得组合权重（含探索）
                log_prob = dist.log_prob(action)  # 正确的 log 概率

                # Store
                states.append(state_env)
                actions.append(action.detach().cpu().numpy())
                log_probs.append(log_prob.item())
                values.append(value.item())

                # Step environment
                next_state_env, reward, terminated, truncated, step_info = env.step(action.detach().cpu().numpy()[0])

                rewards.append(reward)
                reward_vec = step_info.get('reward_vector', np.zeros(1))
                if hasattr(reward_vec, 'cpu'):
                    reward_vec = reward_vec.cpu().numpy()
                reward_vectors.append(reward_vec)

                # Collect reward components
                reward_components = step_info.get('reward_components', {})
                if reward_components:
                    episode_reward_components['absolute_return'] += reward_components.get('absolute_return', 0)
                    episode_reward_components['alpha_return'] += reward_components.get('alpha_return', 0)
                    episode_reward_components['transaction_penalty'] += reward_components.get('transaction_penalty', 0)
                    episode_reward_components['drawdown_penalty'] += reward_components.get('drawdown_penalty', 0)

                # ========== Get step-level information early for action parsing ==========
                current_holdings = step_info.get('positions', {})  # Current stock holdings
                current_weights = step_info.get('weights', {})  # Current stock weights
                target_weights = step_info.get('target_weights', {})  # Target stock weights
                weight_delta = step_info.get('weight_delta', {})  # target - prev
                current_cash = step_info.get('cash', 0)
                uncertainty_exposure = float(step_info.get('uncertainty_exposure', 0.0))
                turnover = float(step_info.get('turnover', 0.0))
                shares_traded = step_info.get('shares_traded', {}) or {}

                # Parse action to human-readable format
                # action_weights is the target portfolio weights for this step
                action_weights = target_weights
                action_strs = []
                for code in env.active_stocks:
                    w = action_weights.get(code, 0)
                    if w > 0.05:  # Only show significant target weights (>5%)
                        action_strs.append(f"{code}:{w*100:.1f}%")
                action_summary = ", ".join(action_strs) if action_strs else "Hold all"

                # Track trade frequency (L1 target weight change beyond threshold)
                l1_weight_change = float(sum(abs(v) for v in weight_delta.values()))
                is_trade_step = l1_weight_change > config.portfolio.rebalance_threshold
                if is_trade_step:
                    episode_trade_count += 1
                actual_trade_step = bool(
                    turnover > 1e-8 or any(abs(float(v)) > 0 for v in shares_traded.values())
                )
                if actual_trade_step:
                    episode_actual_trade_count += 1
                episode_turnover_sum += turnover
                episode_l1_weight_change_sum += l1_weight_change

                dones.append(terminated or truncated)

                episode_reward += reward
                episode_length += 1
                portfolio_value = step_info.get('total_value', config.portfolio.initial_cash)
                portfolio_return = step_info.get('portfolio_return', 0)
                cash_ratio = step_info.get('cash_ratio', 1.0)
                episode_peak_value = max(episode_peak_value, float(portfolio_value))
                step_drawdown = 0.0
                if episode_peak_value > 0:
                    step_drawdown = max(
                        0.0,
                        (episode_peak_value - float(portfolio_value)) / episode_peak_value
                    )
                episode_max_drawdown = max(episode_max_drawdown, step_drawdown)

                # ========== Step-level real-time information ==========
                current_step = step_info.get('step', episode_length)
                current_date = step_info.get('date')
                trade_date = step_info.get('trade_date')
                value_date = step_info.get('value_date', current_date)
                step_reward = reward

                # Print step info for real-time display
                print(f"[{session_id}] Step {current_step}: | Value: {portfolio_value:.2f} | Cash: {current_cash:.2f} ({cash_ratio*100:.1f}%) | Reward: {step_reward:.4f} | Actions: {action_summary}")

                # Collect step details for episode_details
                step_detail = {
                    'step': current_step,
                    'date': str(current_date) if current_date is not None else None,
                    'trade_date': str(trade_date) if trade_date is not None else None,
                    'value_date': str(value_date) if value_date is not None else None,
                    'portfolio_value': float(portfolio_value),
                    'benchmark_value': float(step_info.get('benchmark_value', 0.0)),
                    'benchmark_return': float(step_info.get('benchmark_return', 0.0)),
                    'excess_return': float(step_info.get('excess_return', 0.0)),
                    'cash': float(current_cash),
                    'cash_ratio': float(cash_ratio),
                    'holdings': {k: int(v) for k, v in current_holdings.items()},
                    'weights': {k: float(v) for k, v in current_weights.items()},
                    'target_weights': {k: float(v) for k, v in target_weights.items()},
                    'weight_delta': {k: float(v) for k, v in weight_delta.items()},
                    'l1_weight_change': float(l1_weight_change),
                    'turnover': float(turnover),
                    'actual_trade_step': bool(actual_trade_step),
                    'shares_traded': {k: int(v) for k, v in shares_traded.items()},
                    'uncertainty_exposure': uncertainty_exposure,
                    'step_drawdown': float(step_drawdown),
                    'is_trade_step': bool(is_trade_step),
                    'action': action_summary,
                    'reward': float(step_reward),
                }
                episode_steps.append(step_detail)

                # Update state for real-time display (every step)
                state['current_step'] = current_step
                state['current_date'] = str(current_date) if current_date is not None else None
                state['current_trade_date'] = str(trade_date) if trade_date is not None else None
                state['portfolio_value'] = float(portfolio_value)
                state['cash'] = float(current_cash)
                state['cash_ratio'] = float(cash_ratio)
                state['current_reward'] = float(episode_reward)
                state['step_reward'] = float(step_reward)
                state['current_holdings'] = {k: int(v) for k, v in current_holdings.items()}
                state['current_weights'] = {k: float(v) for k, v in current_weights.items()}
                state['current_target_weights'] = {k: float(v) for k, v in target_weights.items()}
                state['current_weight_delta'] = {k: float(v) for k, v in weight_delta.items()}
                state['current_uncertainty_exposure'] = float(uncertainty_exposure)
                state['current_l1_weight_change'] = float(l1_weight_change)
                state['current_turnover'] = float(turnover)
                state['current_actual_trade_step'] = bool(actual_trade_step)
                state['action_summary'] = action_summary
                # (P1-5) 每 10 步才更新状态文件，减少 IO 开销
                if step % 10 == 0:
                    update_state(session_id, state)

                state_env = next_state_env

                if terminated or truncated:
                    break

            # (P1-5) Episode 结束时强制更新状态文件
            update_state(session_id, state)

            # Check if episode was collected
            if len(states) == 0:
                print(f"[{session_id}] Episode {episode} produced no data, skipping...")
                continue

            # Convert to tensors
            states = torch.FloatTensor(np.array(states)).to(device)
            actions = torch.FloatTensor(np.array(actions)).to(device)
            # (P0-2) actions 形状: (num_steps, 1, N+1) → squeeze 为 (num_steps, N+1) 以匹配 Dirichlet log_prob
            if actions.dim() == 3 and actions.shape[1] == 1:
                actions = actions.squeeze(1)
            old_log_probs = torch.FloatTensor(log_probs).to(device)
            values_arr = np.array(values)
            dones_arr = np.array(dones)

            # Compute GAE advantages.
            # Keep raw advantages for value targets; only normalize the copy
            # used by the PPO policy objective.
            raw_advantages = np.zeros_like(rewards, dtype=np.float32)
            last_advantage = 0

            for t in reversed(range(len(rewards))):
                if dones_arr[t]:
                    next_value = 0
                else:
                    next_value = values_arr[t + 1] if t + 1 < len(values_arr) else 0

                delta = rewards[t] + gamma * next_value - values_arr[t]
                raw_advantages[t] = delta + gamma * gae_lambda * last_advantage
                last_advantage = raw_advantages[t]

            raw_advantages_t = torch.FloatTensor(raw_advantages).to(device)

            # Compute returns (GAE returns 用于 value loss)
            returns = raw_advantages_t + torch.FloatTensor(values_arr).to(device)
            value_returns, return_norm_metrics = normalize_returns_for_value_loss(
                returns,
                enabled=normalize_returns,
                rms=return_rms,
                mode=return_normalization_mode,
                clip=return_normalization_clip,
            )
            state["return_rms_state"] = return_rms.state_dict()
            state["return_norm_enabled"] = normalize_returns

            advantages = raw_advantages_t
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

            # ========== (P0-1, P1-3) Mini-batch PPO 更新（使用 Dirichlet 分布） ==========
            total_loss = 0
            policy_losses = []
            value_losses = []
            entropy_losses = []

            eps_clip = 0.2
            num_samples = states.shape[0]

            for epoch in range(update_epochs):
                # (P1-3) 每个 epoch 打乱数据索引
                perm = torch.randperm(num_samples, device=device)

                for start_idx in range(0, num_samples, ppo_mini_batch_size):
                    end_idx = min(start_idx + ppo_mini_batch_size, num_samples)
                    mb_idx = perm[start_idx:end_idx]

                    mb_states = states[mb_idx]
                    mb_actions = actions[mb_idx]
                    mb_old_log_probs = old_log_probs[mb_idx]
                    mb_advantages = advantages[mb_idx]
                    mb_returns = value_returns[mb_idx]

                    # 前向传播
                    weight_logits, critic_values_update, _, _ = policy(mb_states)
                    state_values = critic_values_update.mean(dim=-1)  # (batch,)

                    # (P0-2) 使用 Dirichlet 分布计算新策略下的 log_prob
                    concentration = F.softmax(weight_logits, dim=-1) * dirichlet_concentration
                    concentration = concentration.clamp(min=1e-3)
                    dist = torch.distributions.Dirichlet(concentration)
                    new_log_probs = dist.log_prob(mb_actions)  # 在新策略下评估旧动作的 log 概率

                    # (P0-1) PPO 裁剪代理目标
                    ratio = torch.exp(new_log_probs - mb_old_log_probs)
                    surr1 = ratio * mb_advantages
                    surr2 = torch.clamp(ratio, 1.0 - eps_clip, 1.0 + eps_clip) * mb_advantages
                    policy_loss = -torch.min(surr1, surr2).mean()

                    # 价值损失 (使用 GAE returns)
                    value_loss = 0.5 * nn.MSELoss()(state_values, mb_returns)

                    # 熵奖励（使用 Dirichlet 分布的熵，带线性退火）
                    entropy = dist.entropy().mean()
                    # P0 退火: entropy_coef 从 0.05 退火到 0.01，同 PPO
                    _ec_start = getattr(config.training, 'entropy_coef', 0.05)
                    _ec_end = getattr(config.training, 'entropy_coef_end', 0.01)
                    _ec_decay = getattr(config.training, 'entropy_decay_steps', 0)
                    if _ec_decay > 0:
                        _progress = min(1.0, episode / max(num_episodes - 1, 1))
                        _ec = _ec_end + (_ec_start - _ec_end) * (1.0 - _progress)
                    else:
                        _ec = _ec_start
                    entropy_bonus = _ec * entropy

                    # 总损失
                    loss = policy_loss + value_loss - entropy_bonus

                    # 反向传播
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    optimizer.step()

                    total_loss += loss.item()
                    policy_losses.append(policy_loss.item())
                    value_losses.append(value_loss.item())
                    entropy_losses.append(-entropy_bonus.item())

            # Update state
            state['episode'] = episode
            state['current_reward'] = float(episode_reward)
            state['portfolio_value'] = float(portfolio_value)
            state['portfolio_return'] = float(portfolio_return)
            state['cash_ratio'] = float(cash_ratio)
            # Clear step info after episode ends
            state.pop('current_step', None)
            state.pop('current_date', None)
            state.pop('current_trade_date', None)
            state.pop('step_reward', None)
            state.pop('current_holdings', None)
            state.pop('current_weights', None)
            state.pop('current_target_weights', None)
            state.pop('current_weight_delta', None)
            state.pop('current_uncertainty_exposure', None)
            state.pop('action_summary', None)

            # ========== Episode End Summary ==========
            episode_return_pct = portfolio_return * 100
            print(f"[{session_id}] Episode {episode + 1} completed | Steps: {episode_length} | Reward: {episode_reward:.4f} | Value: {portfolio_value:.2f} | Return: {episode_return_pct:.2f}%")

            # Update best reward
            is_new_best = episode_reward > best_reward
            if is_new_best:
                best_reward = episode_reward
                state['best_reward'] = float(best_reward)
                # Save best model
                best_model_path = STATE_DIR / f"{session_id}_best.pt"
                policy.save_checkpoint(str(best_model_path))

            # Save metrics for each update (detailed training metrics)
            metrics_entry = {
                'episode': episode,
                'curriculum_phase': state.get('curriculum_phase', 'A'),
                'reward': float(episode_reward),
                'length': episode_length,
                'portfolio_value': float(portfolio_value),
                'portfolio_return': float(portfolio_return),
                'cash_ratio': float(cash_ratio),
                'policy_loss': float(np.mean(policy_losses)),
                'value_loss': float(np.mean(value_losses)),
                'entropy': float(np.mean(entropy_losses)),
            }
            metrics_entry.update(return_norm_metrics)
            state.setdefault('metrics_history', []).append(metrics_entry)

            # Save episode history (episode-level statistics)
            # 与单股票训练页对齐：使用 episode 总贡献，不做 step 均值混合口径
            reward_breakdown = {
                'absolute_return': float(episode_reward_components['absolute_return']),
                'alpha_return': float(episode_reward_components['alpha_return']),
                'transaction_penalty': float(episode_reward_components['transaction_penalty']),
                'drawdown_penalty': float(episode_reward_components['drawdown_penalty']),
            }

            daily_return_stats = compute_daily_return_stats([
                step_info.get('portfolio_value', 0)
                for step_info in episode_steps
                if isinstance(step_info, dict)
            ])

            # Determine if this episode should have details saved (before any processing)
            # Save every 10 episodes OR when episode reward beats current best
            should_save_details = (episode % 10 == 0) or is_new_best
            has_details = False

            # Save episode details to separate file
            if should_save_details:
                try:
                    details_dir = Path("portfolio_state/details") / session_id
                    details_dir.mkdir(parents=True, exist_ok=True)
                    details_file = details_dir / f"ep_{episode}.json"

                    # Collect detailed trajectory if available
                    # Convert numpy arrays to lists for JSON serialization
                    def convert_to_json_serializable(obj):
                        """Convert numpy arrays to Python lists for JSON serialization."""
                        if hasattr(obj, 'tolist'):
                            return obj.tolist()
                        elif isinstance(obj, dict):
                            return {k: convert_to_json_serializable(v) for k, v in obj.items()}
                        elif isinstance(obj, (list, tuple)):
                            return [convert_to_json_serializable(item) for item in obj]
                        else:
                            return obj

                    # Get serializable steps data
                    serializable_steps = convert_to_json_serializable(episode_steps) if 'episode_steps' in locals() else []

                    # Lightweight episode details (避免 OOM: 移除完整 states/actions/reward_vectors)
                    # 原因: 完整保存 trajectory 数据导致磁盘和内存爆炸
                    # - states: ~600K floats × 8 bytes = 4.8MB per episode
                    # - reward_vectors: 5K floats = 40KB per episode
                    # - actions: 4K floats = 32KB per episode
                    # 1000 episodes × 每 10 保存 1 次 = 100 个文件 × 5MB = 500MB+
                    # 修复: 仅保存轻量级摘要数据

                    # 提取轻量级指标 (如果数据存在)
                    step_rewards = []
                    step_portfolio_values = []
                    if 'episode_steps' in locals() and episode_steps:
                        for step_info in episode_steps:
                            if isinstance(step_info, dict):
                                step_rewards.append(float(step_info.get('reward', 0)))
                                step_portfolio_values.append(float(step_info.get('portfolio_value', 0)))

                    episode_details = {
                        'episode': episode,
                        'curriculum_phase': state.get('curriculum_phase', 'A'),
                        'total_reward': float(episode_reward),
                        'portfolio_value': float(portfolio_value),
                        'portfolio_return': float(portfolio_return),
                        'cash_ratio': float(cash_ratio),
                        'episode_length': episode_length,
                        # 轻量级数据: 仅保存 reward 和 portfolio_value 时序
                        'step_rewards': step_rewards,
                        'step_portfolio_values': step_portfolio_values,
                        'daily_return_stats': daily_return_stats,
                        # 轻量 steps: 仅用于前端策略行为复盘，不保存 states/actions 原始大张量。
                        'steps': serializable_steps,
                        # 移除完整模型训练数据以节省 99%+ 磁盘空间和内存
                        # 'reward_vectors': ...,  # 已移除 (可从 metrics_history 重建)
                        # 'actions': ...,         # 已移除 (通常不需要)
                        # 'states': ...,          # 已移除 (最大内存占用源)
                    }

                    with open(details_file, 'w', encoding='utf-8') as f:
                        json.dump(episode_details, f, ensure_ascii=False, indent=2)

                    has_details = True
                    print(f"[{session_id}] Saved episode details: episode={episode}, reward={episode_reward:.4f}")
                except Exception as e:
                    print(f"[{session_id}] Failed to save episode details: {e}")
                    has_details = False

            # Build episode_stats with has_details flag
            episode_stats = {
                'episode': episode,
                'curriculum_phase': state.get('curriculum_phase', 'A'),
                'total_reward': float(episode_reward),
                'portfolio_value': float(portfolio_value),
                'portfolio_return': float(portfolio_return),
                'cash_ratio': float(cash_ratio),
                'episode_length': episode_length,
                'avg_policy_loss': float(np.mean(policy_losses)),
                'avg_value_loss': float(np.mean(value_losses)),
                'avg_entropy': float(np.mean(entropy_losses)),
                'reward_breakdown': reward_breakdown,
                'reward_breakdown_mode': 'episode_sum',
                'max_drawdown': float(episode_max_drawdown),
                'trade_frequency': float(np.clip(episode_trade_count / max(episode_length, 1), 0.0, 1.0)),
                'rebalance_frequency': float(np.clip(episode_trade_count / max(episode_length, 1), 0.0, 1.0)),
                'actual_trade_frequency': float(np.clip(episode_actual_trade_count / max(episode_length, 1), 0.0, 1.0)),
                'avg_turnover': float(episode_turnover_sum / max(episode_length, 1)),
                'avg_l1_weight_change': float(episode_l1_weight_change_sum / max(episode_length, 1)),
                'daily_return_mean': float(daily_return_stats['mean']),
                'daily_return_median': float(daily_return_stats['median']),
                'daily_return_std': float(daily_return_stats['std']),
                'daily_return_min': float(daily_return_stats['min']),
                'daily_return_max': float(daily_return_stats['max']),
                'daily_return_win_rate': float(daily_return_stats['win_rate']),
                'daily_return_count': int(daily_return_stats['count']),
                'daily_return_histogram': daily_return_stats['histogram'],
                'has_details': has_details,
            }
            state.setdefault('episode_history', []).append(episode_stats)

            # Save checkpoint periodically
            if episode % 10 == 0:
                policy.save_checkpoint(str(checkpoint_path))
                update_state(session_id, state)
                print(f"[{session_id}] Episode {episode}: Reward={episode_reward:.2f}, "
                      f"Return={portfolio_return*100:.2f}%, Phase={state.get('curriculum_phase', 'A')}")

            # Check stop flag after update
            current_state = load_state(session_id)
            if stop_requested(session_id, current_state):
                print(f"[{session_id}] Stop requested after episode {episode}, saving and exiting...")
                policy.save_checkpoint(str(checkpoint_path))
                state['status'] = 'cancelled'
                state['end_time'] = datetime.now().isoformat()
                update_state(session_id, state)
                clear_stop_signal(STATE_DIR, session_id)
                return

        # Training completed
        final_model_path = f"./model/portfolio/{session_id}_final.pt"
        os.makedirs(os.path.dirname(final_model_path), exist_ok=True)
        policy.save_checkpoint(final_model_path)

        state['status'] = 'completed'
        state['end_time'] = datetime.now().isoformat()
        state['model_path'] = final_model_path
        update_state(session_id, state)
        clear_stop_signal(STATE_DIR, session_id)

        print(f"[{session_id}] Portfolio training completed! Model saved to {final_model_path}")

    except Exception as e:
        import traceback
        error_msg = str(e)
        full_traceback = traceback.format_exc()
        print(f"[{session_id}] Portfolio training failed: {error_msg}")
        print(full_traceback)

        state['status'] = 'failed'
        state['error_message'] = f"{error_msg}\n\nTraceback:\n{full_traceback}"
        state['end_time'] = datetime.now().isoformat()
        update_state(session_id, state)
        clear_stop_signal(STATE_DIR, session_id)


def main():
    parser = argparse.ArgumentParser(description='Run portfolio training process')
    parser.add_argument('--session-id', required=True, help='Session ID')
    parser.add_argument('--config', required=True, help='JSON config string')
    parser.add_argument('--resume', action='store_true', help='Resume training in same session')

    args = parser.parse_args()

    config_dict = json.loads(args.config)
    run_training(args.session_id, config_dict, resume=args.resume)


if __name__ == '__main__':
    main()
