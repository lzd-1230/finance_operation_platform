"""
Standalone portfolio training script that runs as a separate process.

This allows portfolio training to continue even if the web server restarts.
Similar to train_process.py but for portfolio training.
"""

import os
import sys
import json
import time
import argparse
import numpy as np
from typing import Optional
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
    save_state
)
from portfolio.env_portfolio import PortfolioEnv
from portfolio.networks import PortfolioActorCritic
import torch
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim


STATE_DIR = get_state_dir()


def update_state(session_id: str, state: dict):
    """Update training state file, preserving stop_requested flag."""
    STATE_DIR.mkdir(exist_ok=True)
    state_file = STATE_DIR / f"{session_id}.json"

    # Preserve stop_requested flag from existing state
    existing_state = read_json_with_retry(state_file, retries=2, delay_ms=20, context=session_id)
    if existing_state and existing_state.get('stop_requested'):
        state['stop_requested'] = True

    state['last_updated'] = datetime.now().isoformat()
    atomic_write_json(state_file, state, indent=2)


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
    # Clear stale stop signal at process bootstrap.
    clear_stop_signal(STATE_DIR, session_id)

    # For resume mode, load existing state first
    if resume:
        existing_state = load_state(session_id)
        if existing_state:
            print(f"[{session_id}] Resuming existing session, appending data...")
            state = existing_state
            state['status'] = 'running'
            state['pid'] = os.getpid()
            state['config'] = config_dict  # Update with new config
            # Keep existing metrics_history, episode_history, etc.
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
        config.portfolio.max_stocks = config_dict.get('max_stocks', len(stock_pool))
        config.portfolio.initial_cash = config_dict.get('initial_cash', 1000000.0)
        config.portfolio.use_curriculum = config_dict.get('use_curriculum', True)
        config.portfolio.variable_context = config_dict.get('variable_context', False)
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
        # - env._build_state() 添加 2个账户特征 + 3个预测特征
        # - 所以总维度 = 基础特征 + 5
        state_dim = env._get_num_features() + 5
        policy = PortfolioActorCritic(
            state_dim=state_dim,
            max_stocks=config.portfolio.max_stocks,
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
            {'params': policy.cash_logit, 'lr': 0.0001},
            {'params': policy.critic_value_head.parameters(), 'lr': 0.0001}
        ])

        # Training parameters
        num_episodes = config_dict.get('num_episodes', 1000)
        gamma = 0.99
        gae_lambda = 0.95
        update_epochs = 10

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
            if len(optimizer.param_groups) >= 1:
                optimizer.param_groups[0]['lr'] = base_lr
                optimizer.param_groups[1]['lr'] = head_lr
                optimizer.param_groups[2]['lr'] = head_lr
                if len(optimizer.param_groups) > 3:
                    optimizer.param_groups[3]['lr'] = head_lr
                optimizer.param_groups[-1]['lr'] = head_lr
                print(f"[{session_id}] Overrode learning rates: base={base_lr}, head={head_lr}")

            # Restore start episode
            start_episode = state.get('episode', 0)
            print(f"[{session_id}] Resuming from episode {start_episode}")
        else:
            # Load pretrained model if specified (for new training)
            pretrained_path = config_dict.get('pretrained_model_path')
            if pretrained_path and os.path.exists(pretrained_path):
                print(f"[{session_id}] Loading pretrained model from {pretrained_path}")
                policy.load_pretrained_backbone(pretrained_path)
                # Freeze backbone for curriculum phase A
                if config.portfolio.use_curriculum:
                    policy.freeze_backbone()
                    state['curriculum_phase'] = 'A'
                    print(f"[{session_id}] Curriculum Phase A: Backbone frozen")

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
            portfolio_value = 0
            portfolio_return = 0
            cash_ratio = 0

            for step in range(1000):  # max steps per episode
                # Check stop flag during episode
                if step % 10 == 0:
                    current_state = load_state(session_id)
                    if stop_requested(session_id, current_state):
                        break

                # Convert to tensor
                state_tensor = torch.FloatTensor(state_env).unsqueeze(0).to(device)

                # Get action
                with torch.no_grad():
                    weight_logits, value, _, _ = policy(state_tensor)

                # Use softmax weights
                weights = F.softmax(weight_logits, dim=-1)
                action = weights

                # Calculate log prob
                action_log_probs = torch.log(weights + 1e-8)
                log_prob = action_log_probs.mean()

                # Store
                states.append(state_env)
                actions.append(action.detach().cpu().numpy())
                log_probs.append(log_prob.item())
                values.append(value.item())

                # Step environment
                next_state_env, reward, terminated, truncated, step_info = env.step(action.detach().cpu().numpy()[0])

                rewards.append(reward)
                reward_vec = step_info.get('reward_vector', torch.zeros(5))
                if hasattr(reward_vec, 'cpu'):
                    reward_vec = reward_vec.cpu().numpy()
                reward_vectors.append(reward_vec)
                dones.append(terminated or truncated)

                episode_reward += reward
                episode_length += 1
                portfolio_value = step_info.get('total_value', 0)
                portfolio_return = step_info.get('portfolio_return', 0)
                cash_ratio = step_info.get('cash_ratio', 0)

                state_env = next_state_env

                if terminated or truncated:
                    break

            # Check if episode was collected
            if len(states) == 0:
                print(f"[{session_id}] Episode {episode} produced no data, skipping...")
                continue

            # Convert to tensors
            states = torch.FloatTensor(np.array(states)).to(device)
            actions = torch.FloatTensor(np.array(actions)).to(device)
            old_log_probs = torch.FloatTensor(log_probs).to(device)
            values_arr = np.array(values)
            dones_arr = np.array(dones)

            # Compute GAE advantages
            advantages = np.zeros_like(rewards)
            last_advantage = 0

            for t in reversed(range(len(rewards))):
                if dones_arr[t]:
                    next_value = 0
                else:
                    next_value = values_arr[t + 1] if t + 1 < len(values_arr) else 0

                delta = rewards[t] + gamma * next_value - values_arr[t]
                advantages[t] = delta + gamma * gae_lambda * last_advantage
                last_advantage = advantages[t]

            advantages = torch.FloatTensor(advantages).to(device)
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            # Compute returns
            returns = advantages + torch.FloatTensor(values_arr).to(device)

            # PPO update
            total_loss = 0
            policy_losses = []
            value_losses = []
            entropy_losses = []

            for epoch in range(update_epochs):
                # Forward pass
                weight_logits, state_values, _, head_values = policy(states)

                # Current weights and log probs
                current_weights = F.softmax(weight_logits, dim=-1)
                current_log_probs = torch.log(current_weights + 1e-8)

                # Policy loss
                policy_loss = F.mse_loss(current_weights, actions)

                # Entropy
                entropy = -(current_weights * current_log_probs).sum(dim=-1).mean()

                # Value loss (MHV if enabled, else single head)
                if head_values is not None and len(head_values) > 0:
                    mhv_loss = 0
                    head_weights = [1.0, 0.5, 5.0, 0.3, 1.0]
                    for i in range(min(5, head_values.shape[1])):
                        head_value = head_values[:, i]
                        mhv_loss += head_weights[i] * nn.MSELoss()(head_value, returns)
                    value_loss = mhv_loss / sum(head_weights)
                else:
                    value_loss = nn.MSELoss()(state_values.squeeze(), returns)

                entropy_loss = -entropy.mean()

                # Total loss
                loss = policy_loss + 0.5 * value_loss + 0.01 * entropy_loss

                # Backward
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()

                total_loss += loss.item()
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropy_losses.append(entropy_loss.item())

            # Update state
            state['episode'] = episode
            state['current_reward'] = float(episode_reward)
            state['portfolio_value'] = float(portfolio_value)
            state['portfolio_return'] = float(portfolio_return)
            state['cash_ratio'] = float(cash_ratio)

            # Update best reward
            if episode_reward > best_reward:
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
            state.setdefault('metrics_history', []).append(metrics_entry)

            # Save episode history (episode-level statistics)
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
            }
            state.setdefault('episode_history', []).append(episode_stats)

            # Save episode details to separate file (every 10 episodes or best/worst)
            is_best = episode_reward > best_reward
            if is_best or episode % 10 == 0:
                try:
                    details_dir = Path("portfolio_state/details") / session_id
                    details_dir.mkdir(parents=True, exist_ok=True)

                    details_file = details_dir / f"ep_{episode}.json"

                    # Collect detailed trajectory if available
                    episode_details = {
                        'episode': episode,
                        'curriculum_phase': state.get('curriculum_phase', 'A'),
                        'total_reward': float(episode_reward),
                        'portfolio_value': float(portfolio_value),
                        'portfolio_return': float(portfolio_return),
                        'cash_ratio': float(cash_ratio),
                        'episode_length': episode_length,
                        'reward_vectors': reward_vectors if 'reward_vectors' in locals() else [],
                        'actions': actions if 'actions' in locals() else [],
                        'states': states.tolist() if 'states' in locals() and hasattr(states, 'tolist') else [],
                    }

                    with open(details_file, 'w', encoding='utf-8') as f:
                        json.dump(episode_details, f, ensure_ascii=False, indent=2)

                    print(f"[{session_id}] Saved episode details: episode={episode}, reward={episode_reward:.4f}")
                except Exception as e:
                    print(f"[{session_id}] Failed to save episode details: {e}")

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
