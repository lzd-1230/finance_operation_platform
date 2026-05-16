"""
Portfolio Training Script

组合训练脚本，支持课程学习。
"""

import os
import sys
import time
import json
from typing import Dict, List, Optional, Callable
from dataclasses import asdict
from abc import ABC, abstractmethod

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core.config import SystemConfig, PortfolioConfig
from .env_portfolio import PortfolioEnv
from .networks import PortfolioActorCritic
from agents.ppo import PPOAgent


class PortfolioTrainingCallback(ABC):
    """Portfolio training callback interface (compatible with training/callbacks.py)"""

    @abstractmethod
    def on_training_start(self, config: Dict) -> None:
        """Called when training starts"""
        pass

    @abstractmethod
    def on_episode_start(self, episode: int, info: Dict) -> None:
        """Called at the start of each episode"""
        pass

    @abstractmethod
    def on_step(self, step: int, episode: int, info: Dict) -> None:
        """Called after each environment step"""
        pass

    @abstractmethod
    def on_update(self, update_count: int, metrics: Dict) -> None:
        """Called after each policy update"""
        pass

    @abstractmethod
    def on_episode_end(self, episode: int, stats: Dict) -> None:
        """Called at the end of each episode"""
        pass

    @abstractmethod
    def on_training_end(self, final_stats: Dict) -> None:
        """Called when training ends"""
        pass

    @abstractmethod
    def on_checkpoint_saved(self, episode: int, path: str) -> None:
        """Called when a checkpoint is saved"""
        pass


class PortfolioLoggingCallback(PortfolioTrainingCallback):
    """Console and file logging for portfolio training"""

    def __init__(self, log_dir: str, log_interval: int = 10):
        self.log_dir = log_dir
        self.log_interval = log_interval
        self.log_file = None

    def on_training_start(self, config: Dict) -> None:
        os.makedirs(self.log_dir, exist_ok=True)
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = os.path.join(self.log_dir, f"portfolio_training_{timestamp}.log")
        self.log_file = open(log_path, 'w', encoding='utf-8')
        self.log_file.write(f"Portfolio Training started\n")
        self.log_file.write(f"Config: {json.dumps(config, indent=2, default=str)}\n")
        self.log_file.flush()

    def on_episode_start(self, episode: int, info: Dict) -> None:
        pass  # Steps logged at episode end

    def on_step(self, step: int, episode: int, info: Dict) -> None:
        pass

    def on_update(self, update_count: int, metrics: Dict) -> None:
        if self.log_file:
            self.log_file.write(
                f"Update {update_count}: "
                f"Loss={metrics.get('total_loss', 0):.6f}, "
                f"Policy={metrics.get('policy_loss', 0):.6f}, "
                f"Value={metrics.get('value_loss', 0):.6f}\n"
            )
            self.log_file.flush()

    def on_episode_end(self, episode: int, stats: Dict) -> None:
        msg = (f"Episode {episode}: "
                f"Reward={stats.get('episode_reward', 0):.2f}, "
                f"Return={stats.get('final_return', 0)*100:.2f}%, "
                f"Value={stats.get('final_value', 0):,.2f}")
        print(msg)
        if self.log_file:
            self.log_file.write(msg + "\n")
            self.log_file.flush()

    def on_training_end(self, final_stats: Dict) -> None:
        msg = f"Training completed. Best reward: {final_stats.get('best_reward', 0):.2f}"
        print(msg)
        if self.log_file:
            self.log_file.write(msg + "\n")
            self.log_file.close()

    def on_checkpoint_saved(self, episode: int, path: str) -> None:
        msg = f"Checkpoint saved: {path}"
        print(msg)
        if self.log_file:
            self.log_file.write(msg + "\n")
            self.log_file.flush()


class PortfolioWebSocketCallback(PortfolioTrainingCallback):
    """WebSocket callback for real-time training progress (for Gateway integration)"""

    def __init__(self, send_func: Optional[Callable[[Dict], None]] = None):
        """
        Initialize WebSocket callback.

        Args:
            send_func: Function to send messages via WebSocket
        """
        self.send = send_func
        self.step_buffer: List[Dict] = []
        self.buffer_size = 10
        self.episode_count = 0

    def on_training_start(self, config: Dict) -> None:
        if self.send:
            self.send({
                'type': 'portfolio_training_start',
                'config': config
            })

    def on_episode_start(self, episode: int, info: Dict) -> None:
        self.episode_count = episode

    def on_step(self, step: int, episode: int, info: Dict) -> None:
        self.step_buffer.append({
            'step': step,
            'episode': episode,
            'total_value': info.get('total_value', 0),
            'reward': info.get('reward', 0)
        })

        if len(self.step_buffer) >= self.buffer_size:
            if self.send:
                self.send({
                    'type': 'portfolio_step_batch',
                    'data': self.step_buffer
                })
            self.step_buffer = []

    def on_update(self, update_count: int, metrics: Dict) -> None:
        if self.send:
            self.send({
                'type': 'portfolio_update',
                'update_count': update_count,
                **metrics
            })

    def on_episode_end(self, episode: int, stats: Dict) -> None:
        # Flush remaining step buffer
        if self.step_buffer and self.send:
            self.send({
                'type': 'portfolio_step_batch',
                'data': self.step_buffer
            })
            self.step_buffer = []

        if self.send:
            self.send({
                'type': 'portfolio_episode_end',
                'episode': episode,
                **stats
            })

    def on_training_end(self, final_stats: Dict) -> None:
        if self.send:
            self.send({
                'type': 'portfolio_training_end',
                **final_stats
            })

    def on_checkpoint_saved(self, episode: int, path: str) -> None:
        if self.send:
            self.send({
                'type': 'portfolio_checkpoint_saved',
                'episode': episode,
                'path': path
            })


class CompositePortfolioCallback(PortfolioTrainingCallback):
    """Combines multiple callbacks into one"""

    def __init__(self, callbacks: List[PortfolioTrainingCallback]):
        self.callbacks = callbacks

    def add(self, callback: PortfolioTrainingCallback) -> None:
        self.callbacks.append(callback)

    def on_training_start(self, config: Dict) -> None:
        for cb in self.callbacks:
            cb.on_training_start(config)

    def on_episode_start(self, episode: int, info: Dict) -> None:
        for cb in self.callbacks:
            cb.on_episode_start(episode, info)

    def on_step(self, step: int, episode: int, info: Dict) -> None:
        for cb in self.callbacks:
            cb.on_step(step, episode, info)

    def on_update(self, update_count: int, metrics: Dict) -> None:
        for cb in self.callbacks:
            cb.on_update(update_count, metrics)

    def on_episode_end(self, episode: int, stats: Dict) -> None:
        for cb in self.callbacks:
            cb.on_episode_end(episode, stats)

    def on_training_end(self, final_stats: Dict) -> None:
        for cb in self.callbacks:
            cb.on_training_end(final_stats)

    def on_checkpoint_saved(self, episode: int, path: str) -> None:
        for cb in self.callbacks:
            cb.on_checkpoint_saved(episode, path)


class PortfolioTrainer:
    """组合训练器"""

    def __init__(
        self,
        config: SystemConfig,
        checkpoint_dir: str = "./model/portfolio",
        log_dir: str = "./logs/portfolio",
        progress_callback: Optional[Callable] = None,
        callbacks: Optional[List[PortfolioTrainingCallback]] = None
    ):
        """
        初始化训练器

        Args:
            config: SystemConfig 实例
            checkpoint_dir: 检查点保存目录
            log_dir: 日志目录
            progress_callback: 进度回调函数（兼容性保留）
            callbacks: 训练回调列表
        """
        self.config = config
        self.portfolio_config = config.portfolio
        self.checkpoint_dir = checkpoint_dir
        self.log_dir = log_dir
        self.progress_callback = progress_callback
        self.callbacks = callbacks or []

        # 创建目录
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        # 设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[PortfolioTrainer] Using device: {self.device}")

        # 环境
        self.env = PortfolioEnv(config)

        # 网络
        # 维度计算：
        # - _get_num_features() 返回基础特征数（OHLCV + 技术指标）
        # - env._build_state() 在基础特征上添加 2个账户特征
        # - 所以总维度 = 基础特征 + 2
        state_dim = self.env._get_num_features() + 2
        actual_num_stocks = self.portfolio_config.max_stocks
        upper_bound = (
            self.portfolio_config.max_stocks_upper_bound
            if getattr(self.portfolio_config, 'max_stocks_upper_bound', 0) > 0
            else actual_num_stocks
        )
        self.policy = PortfolioActorCritic(
            state_dim=state_dim,
            max_stocks=upper_bound,
            action_dim=actual_num_stocks,
            hidden_dim=config.model.hidden_dim,
            n_attention_heads=self.portfolio_config.n_attention_heads,
            n_attention_layers=self.portfolio_config.n_attention_layers,
            dropout=config.model.dropout,
            use_return_prediction=config.return_prediction.enabled,
            return_pred_horizons=config.return_prediction.horizons if config.return_prediction.enabled else (1, 5, 10)
        ).to(self.device)

        # 优化器
        optimizer_groups = [
            {'params': self.policy.backbone.parameters(), 'lr': config.training.lr_actor * 0.1},
            {'params': self.policy.cross_attention.parameters(), 'lr': config.training.lr_actor},
            {'params': self.policy.actor_weight_head.parameters(), 'lr': config.training.lr_actor},
            {'params': self.policy.cash_logit.parameters(), 'lr': config.training.lr_actor},
            {'params': self.policy.critic_value_head.parameters(), 'lr': config.training.lr_critic}
        ]
        if self.policy.return_prediction_head is not None:
            optimizer_groups.append({
                'params': self.policy.return_prediction_head.parameters(),
                'lr': config.training.lr_actor,
            })
        self.optimizer = optim.Adam(optimizer_groups)

        # 学习率调度器
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=100,
            gamma=0.95
        )

        # 训练状态
        self.episode = 0
        self.total_steps = 0
        self.best_reward = -float('inf')

        # TensorBoard
        self.writer = SummaryWriter(log_dir)

        # 课程学习状态
        self.curriculum_phase = 'A'  # 'A' or 'B'
        self.backbone_frozen = False

        # 更新计数
        self.update_count = 0

    def add_callback(self, callback: PortfolioTrainingCallback) -> None:
        """添加回调"""
        self.callbacks.append(callback)

    def _trigger_callbacks(self, event: str, **kwargs) -> None:
        """触发所有回调"""
        for cb in self.callbacks:
            callback_method = getattr(cb, f'on_{event}', None)
            if callback_method:
                callback_method(**kwargs)

    def load_pretrained_single_stock(self, checkpoint_path: str) -> None:
        """
        加载单股票预训练模型

        Args:
            checkpoint_path: 检查点路径
        """
        print(f"[PortfolioTrainer] Loading pretrained single-stock model from {checkpoint_path}")
        self.policy.load_pretrained_backbone(checkpoint_path)

        # 启动课程学习 Phase A
        if self.portfolio_config.use_curriculum:
            self._start_curriculum_phase_a()

    def _start_curriculum_phase_a(self) -> None:
        """开始课程学习 Phase A（冻结 backbone）"""
        self.curriculum_phase = 'A'
        self.policy.freeze_backbone()
        self.backbone_frozen = True
        print(f"[PortfolioTrainer] Curriculum Phase A: Backbone frozen for {self.portfolio_config.curriculum_phase_a_episodes} episodes")

    def _start_curriculum_phase_b(self) -> None:
        """开始课程学习 Phase B（解冻 backbone）"""
        self.curriculum_phase = 'B'
        self.policy.unfreeze_backbone()
        self.backbone_frozen = False

        # 降低学习率
        for param_group in self.optimizer.param_groups:
            param_group['lr'] *= self.portfolio_config.curriculum_phase_b_lr_factor

        print(f"[PortfolioTrainer] Curriculum Phase B: Backbone unfrozen with reduced LR")

    def collect_episode(self, max_steps: int = 1000, collect_details: bool = False) -> Dict:
        """
        收集一个 episode 的数据

        Args:
            max_steps: 最大步数
            collect_details: 是否收集每一步的详细信息（用于详情面板展示）

        Returns:
            Episode 数据字典
        """
        states = []
        actions = []
        rewards = []
        reward_vectors = []  # 新增：收集MHV奖励向量
        log_probs = []
        values = []
        dones = []

        # 详细信息收集（用于详情面板）
        step_details = [] if collect_details else None

        state, info = self.env.reset()
        episode_reward = 0
        episode_length = 0

        for step in range(max_steps):
            # 转换为 tensor
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

            # 获取动作
            with torch.no_grad():
                weight_logits, value, _, _ = self.policy(state_tensor)

            # 直接使用 softmax 权重（确定性策略）
            # 方案 A：直接权重分配，支持细粒度组合权重
            weights = F.softmax(weight_logits, dim=-1)
            action = weights

            # 计算对数概率（用于 PPO 更新）
            # 使用 softmax 后的对数概率
            action_log_probs = torch.log(weights + 1e-8)
            # 取平均作为策略的对数概率（简化版）
            log_prob = action_log_probs.mean()

            # Store
            states.append(state)
            actions.append(action.detach().cpu().numpy())
            log_probs.append(log_prob.item())
            values.append(value.item())

            # Step
            next_state, reward, terminated, truncated, info = self.env.step(action.detach().cpu().numpy()[0])

            # 收集详细信息（用于详情面板）
            if collect_details:
                step_details.append({
                    'step': step,
                    'portfolio_value': info.get('total_value', 0),
                    'cash': info.get('cash', 0),
                    'cash_ratio': info.get('cash_ratio', 0),
                    'benchmark_value': info.get('benchmark_value', 0),
                    'benchmark_return': info.get('benchmark_return', 0),
                    'excess_return': info.get('excess_return', 0),
                    'weights': info.get('weights', {}),
                    'target_weights': info.get('target_weights', {}),
                    'weight_delta': info.get('weight_delta', {}),
                    'turnover': info.get('turnover', 0),
                    'transaction_cost': info.get('transaction_cost', 0),
                    'shares_traded': info.get('shares_traded', {}),
                    'uncertainty_exposure': info.get('uncertainty_exposure', 0.0),
                    'is_trade_step': bool(
                        sum(abs(v) for v in (info.get('weight_delta', {}) or {}).values())
                        > getattr(self.portfolio_config, 'rebalance_threshold', 0.05)
                    ),
                    'positions': info.get('positions', {}),
                    'reward': reward,
                    'action': action.detach().cpu().numpy()[0].tolist() if hasattr(action, 'detach') else action[0].tolist(),
                })

            rewards.append(reward)
            reward_vec = info.get('reward_vector', np.zeros(5))
            # 确保 reward_vector 是 numpy array
            if hasattr(reward_vec, 'cpu'):
                reward_vec = reward_vec.cpu().numpy() if hasattr(reward_vec, 'numpy') else reward_vec.detach().numpy()
            reward_vectors.append(np.asarray(reward_vec, dtype=np.float32))
            dones.append(terminated or truncated)

            episode_reward += reward
            episode_length += 1
            self.total_steps += 1

            state = next_state

            if terminated or truncated:
                break

        result = {
            'states': np.array(states),
            'actions': np.array(actions),
            'rewards': np.array(rewards),
            'reward_vectors': np.array(reward_vectors),  # 新增：返回奖励向量
            'log_probs': np.array(log_probs),
            'values': np.array(values),
            'dones': np.array(dones),
            'episode_reward': episode_reward,
            'episode_length': episode_length,
            'final_value': info.get('total_value', 0),
            'final_return': info.get('portfolio_return', 0)
        }

        # 添加详细信息
        if collect_details and step_details:
            result['step_details'] = step_details

        return result

    def compute_gae(self, rewards: np.ndarray, values: np.ndarray, dones: np.ndarray,
                    gamma: float = 0.99, gae_lambda: float = 0.95) -> np.ndarray:
        """
        计算 GAE (Generalized Advantage Estimation)

        Args:
            rewards: 奖励数组
            values: 价值数组
            dones: 结束标记数组
            gamma: 折扣因子
            gae_lambda: GAE lambda

        Returns:
            优势估计数组
        """
        advantages = np.zeros_like(rewards)
        last_advantage = 0

        for t in reversed(range(len(rewards))):
            if dones[t]:
                next_value = 0
            else:
                next_value = values[t + 1] if t + 1 < len(values) else 0

            delta = rewards[t] + gamma * next_value - values[t]
            advantages[t] = delta + gamma * gae_lambda * last_advantage
            last_advantage = advantages[t]

        return advantages

    def _get_head_target(self, head_idx: int, episode_data: Dict, gamma: float = 0.99) -> torch.Tensor:
        """
        获取MHV各头的目标值

        Args:
            head_idx: 头索引 (0-4)
            episode_data: Episode数据
            gamma: 折扣因子

        Returns:
            目标值张量
        """
        reward_vectors = episode_data['reward_vectors']  # (T, 5)
        dones = episode_data['dones']

        # 计算每个头的折扣回报
        targets = []
        running_return = 0

        for t in reversed(range(len(reward_vectors))):
            if dones[t]:
                running_return = 0
            running_return = reward_vectors[t, head_idx] + gamma * running_return
            targets.insert(0, running_return)

        return torch.FloatTensor(targets).to(self.device)

    def update_policy(self, episode_data: Dict, update_epochs: int = 10) -> Dict:
        """
        更新策略

        Args:
            episode_data: Episode 数据
            update_epochs: 更新轮数

        Returns:
            训练统计字典
        """
        states = torch.FloatTensor(episode_data['states']).to(self.device)
        actions = torch.FloatTensor(episode_data['actions']).to(self.device)
        old_log_probs = torch.FloatTensor(episode_data['log_probs']).to(self.device)
        rewards = episode_data['rewards']
        values = episode_data['values']
        dones = episode_data['dones']

        # Compute advantages
        advantages = self.compute_gae(rewards, values, dones)
        advantages = torch.FloatTensor(advantages).to(self.device)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Compute returns
        returns = advantages + torch.FloatTensor(values).to(self.device)

        # PPO update
        total_loss = 0
        policy_losses = []
        value_losses = []
        entropy_losses = []

        for epoch in range(update_epochs):
            # Forward pass
            weight_logits, state_values, _, head_values = self.policy(states)

            # 计算当前策略的 softmax 权重和对数概率
            current_weights = F.softmax(weight_logits, dim=-1)
            current_log_probs = torch.log(current_weights + 1e-8)

            # Policy loss: 使用确定性权重的 KL 散度近似
            # 简化策略梯度：直接最小化权重变化的负对数似然
            # 对于确定性策略，我们使用权重的均方误差作为代理损失
            policy_loss = F.mse_loss(current_weights, actions)

            # Entropy bonus（基于 softmax 权重的熵）
            entropy = -(current_weights * current_log_probs).sum(dim=-1).mean()

            # Value loss: 使用MHV多头价值估计
            if self.config.training.use_mhv and head_values is not None:
                # MHV loss: 每个头独立计算与对应奖励组件的TD误差
                mhv_loss = 0
                head_weights = [1.0, 0.5, 5.0, 0.3, 1.0]  # Head权重对应奖励权重

                for i in range(5):
                    head_value = head_values[:, i]
                    head_target = self._get_head_target(i, episode_data)
                    mhv_loss += head_weights[i] * nn.MSELoss()(head_value, head_target)

                # 归一化loss
                value_loss = mhv_loss / sum(head_weights)
            else:
                # 单头loss（兼容模式）
                value_loss = nn.MSELoss()(state_values.squeeze(), returns)

            # Entropy bonus
            entropy_loss = -entropy.mean()

            # Total loss
            loss = policy_loss + 0.5 * value_loss + 0.01 * entropy_loss

            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()

            total_loss += loss.item()
            policy_losses.append(policy_loss.item())
            value_losses.append(value_loss.item())
            entropy_losses.append(entropy_loss.item())

        return {
            'total_loss': total_loss / update_epochs,
            'policy_loss': np.mean(policy_losses),
            'value_loss': np.mean(value_losses),
            'entropy': np.mean(entropy_losses)
        }

    def train(self, num_episodes: int, save_interval: int = 10) -> None:
        """
        训练

        Args:
            num_episodes: Episode 数量
            save_interval: 保存间隔
        """
        print(f"[PortfolioTrainer] Starting training for {num_episodes} episodes")

        # 触发训练开始回调
        config_dict = {
            'num_episodes': num_episodes,
            'stock_pool': self.portfolio_config.stock_pool,
            'curriculum_phase_a_episodes': self.portfolio_config.curriculum_phase_a_episodes,
            'lr_actor': self.config.training.lr_actor,
            'lr_critic': self.config.training.lr_critic,
        }
        self._trigger_callbacks('training_start', config=config_dict)

        for episode in range(num_episodes):
            self.episode = episode

            # 触发 episode 开始回调
            self._trigger_callbacks('episode_start', episode=episode, info={
                'curriculum_phase': self.curriculum_phase
            })

            # Check curriculum transition
            if (self.curriculum_phase == 'A' and
                episode >= self.portfolio_config.curriculum_phase_a_episodes):
                self._start_curriculum_phase_b()

            # Collect episode - 收集详情数据用于最佳/最差/每10个episode
            # 判断是否需要收集详细信息
            is_best_reward = (episode == 0) or (episode_data['episode_reward'] >= self.best_reward and episode > 0)
            # 收集episode数据（先不收集详情）
            episode_data = self.collect_episode(collect_details=False)

            # 判断是否需要保存详情数据（最佳/最差/每10个episode）
            # 需要先收集episode数据后才能判断
            is_best_reward = (episode == 0) or (episode > 0 and episode_data['episode_reward'] >= self.best_reward)
            # 最差奖励
            if not hasattr(self, '_worst_reward') or self._worst_reward is None:
                self._worst_reward = episode_data['episode_reward']
            is_worst_reward = episode_data['episode_reward'] <= self._worst_reward
            if is_worst_reward:
                self._worst_reward = episode_data['episode_reward']
            # 每10个episode保存一次
            should_save_details = (episode % 10 == 0) or is_best_reward or is_worst_reward

            # 如果需要保存详情，重新收集一次（带详情）
            if should_save_details:
                episode_data = self.collect_episode(collect_details=True)

                # 保存详情到文件
                self._save_episode_details(episode, episode_data)

            # Update policy
            if len(episode_data['states']) > 0:
                train_stats = self.update_policy(episode_data)
                self.update_count += 1

                # 触发更新回调
                self._trigger_callbacks('update', update_count=self.update_count, metrics=train_stats)

                # Logging
                self.writer.add_scalar('Train/episode_reward', episode_data['episode_reward'], episode)
                self.writer.add_scalar('Train/episode_length', episode_data['episode_length'], episode)
                self.writer.add_scalar('Train/total_value', episode_data['final_value'], episode)
                self.writer.add_scalar('Train/portfolio_return', episode_data['final_return'], episode)
                self.writer.add_scalar('Train/policy_loss', train_stats['policy_loss'], episode)
                self.writer.add_scalar('Train/value_loss', train_stats['value_loss'], episode)
                self.writer.add_scalar('Train/entropy', train_stats['entropy'], episode)

                # Print progress
                if episode % 10 == 0:
                    print(f"Episode {episode}: Reward={episode_data['episode_reward']:.2f}, "
                          f"Return={episode_data['final_return']*100:.2f}%, "
                          f"Length={episode_data['episode_length']}, "
                          f"Phase={self.curriculum_phase}")

                # 保存最佳模型
                best_checkpoint_saved = False
                if episode_data['episode_reward'] > self.best_reward:
                    self.best_reward = episode_data['episode_reward']
                    self.save_checkpoint('best_model.pt')
                    best_checkpoint_saved = True

                # 保存检查点
                checkpoint_saved = False
                if episode > 0 and episode % save_interval == 0:
                    self.save_checkpoint(f'checkpoint_{episode}.pt')
                    checkpoint_saved = True

                # 触发检查点保存回调
                if best_checkpoint_saved:
                    self._trigger_callbacks('checkpoint_saved',
                        episode=episode,
                        path=os.path.join(self.checkpoint_dir, 'best_model.pt')
                    )
                if checkpoint_saved:
                    self._trigger_callbacks('checkpoint_saved',
                        episode=episode,
                        path=os.path.join(self.checkpoint_dir, f'checkpoint_{episode}.pt')
                    )

                # 触发 episode 结束回调
                episode_stats = {
                    'episode_reward': episode_data['episode_reward'],
                    'episode_length': episode_data['episode_length'],
                    'final_value': episode_data['final_value'],
                    'final_return': episode_data['final_return'],
                    'portfolio_return': episode_data['final_return'],
                    'curriculum_phase': self.curriculum_phase,
                    'best_reward': self.best_reward,
                    'phase': self.curriculum_phase
                }
                self._trigger_callbacks('episode_end', episode=episode, stats=episode_stats)

                # Progress callback (兼容性保留)
                if self.progress_callback:
                    self.progress_callback({
                        'episode': episode,
                        'total_episodes': num_episodes,
                        'reward': episode_data['episode_reward'],
                        'return': episode_data['final_return'],
                        'value': episode_data['final_value'],
                        'phase': self.curriculum_phase
                    })

            # Step scheduler
            self.scheduler.step()

        # 触发训练结束回调
        final_stats = {
            'best_reward': self.best_reward,
            'total_episodes': num_episodes,
            'total_updates': self.update_count,
            'curriculum_phase': self.curriculum_phase
        }
        self._trigger_callbacks('training_end', final_stats=final_stats)

        print(f"[PortfolioTrainer] Training completed. Best reward: {self.best_reward:.2f}")
        self.writer.close()

    def save_checkpoint(self, filename: str) -> None:
        """保存检查点"""
        path = os.path.join(self.checkpoint_dir, filename)
        torch.save({
            'episode': self.episode,
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_reward': self.best_reward,
            'curriculum_phase': self.curriculum_phase,
            'config': asdict(self.config)
        }, path)
        print(f"[PortfolioTrainer] Checkpoint saved: {path}")

        # 触发检查点保存回调
        self._trigger_callbacks('checkpoint_saved', episode=self.episode, path=path)

    def _save_episode_details(self, episode: int, episode_data: Dict) -> None:
        """保存episode详情到文件（用于前端详情面板）"""
        try:
            from pathlib import Path

            # 获取session_id（从checkpoint_dir中提取）
            session_id = os.path.basename(self.checkpoint_dir)

            # 详情保存目录：portfolio_state/details/{session_id}/
            details_dir = Path("portfolio_state") / "details" / session_id
            details_dir.mkdir(parents=True, exist_ok=True)

            details_file = details_dir / f"ep_{episode}.json"

            # 格式化step_details
            steps = []
            if 'step_details' in episode_data and episode_data['step_details']:
                for step_detail in episode_data['step_details']:
                    # 将numpy数组转换为可序列化的列表
                    action = step_detail.get('action', [])
                    if hasattr(action, 'tolist'):
                        action = action.tolist()

                    steps.append({
                        'step': step_detail.get('step', 0),
                        'portfolio_value': float(step_detail.get('portfolio_value', 0)),
                        'cash': float(step_detail.get('cash', 0)),
                        'cash_ratio': float(step_detail.get('cash_ratio', 0)),
                        'benchmark_value': float(step_detail.get('benchmark_value', 0)),
                        'benchmark_return': float(step_detail.get('benchmark_return', 0)),
                        'excess_return': float(step_detail.get('excess_return', 0)),
                        'weights': {k: float(v) for k, v in step_detail.get('weights', {}).items()},
                        'target_weights': {k: float(v) for k, v in step_detail.get('target_weights', {}).items()},
                        'weight_delta': {k: float(v) for k, v in step_detail.get('weight_delta', {}).items()},
                        'turnover': float(step_detail.get('turnover', 0)),
                        'transaction_cost': float(step_detail.get('transaction_cost', 0)),
                        'shares_traded': {k: int(v) for k, v in step_detail.get('shares_traded', {}).items()},
                        'uncertainty_exposure': float(step_detail.get('uncertainty_exposure', 0.0)),
                        'is_trade_step': bool(step_detail.get('is_trade_step', False)),
                        'positions': {k: int(v) for k, v in step_detail.get('positions', {}).items()},
                        'reward': float(step_detail.get('reward', 0)),
                        'action': action,
                    })

            # 保存详情数据
            detail_data = {
                'episode': episode,
                'total_reward': float(episode_data['episode_reward']),
                'episode_length': int(episode_data['episode_length']),
                'final_value': float(episode_data['final_value']),
                'final_return': float(episode_data['final_return']),
                'curriculum_phase': self.curriculum_phase,
                'steps': steps,
            }

            with open(details_file, "w", encoding="utf-8") as f:
                json.dump(detail_data, f, ensure_ascii=False, indent=2)

            detail_type = '最佳' if episode_data['episode_reward'] >= self.best_reward else '最差' if episode_data['episode_reward'] == getattr(self, '_worst_reward', float('inf')) else '定期'
            print(f"[PortfolioTrainer] Episode details saved: {details_file} (type: {detail_type})")

        except Exception as e:
            print(f"[PortfolioTrainer] Failed to save episode details: {e}")

    def load_checkpoint(self, filename: str) -> None:
        """加载检查点"""
        path = os.path.join(self.checkpoint_dir, filename)
        if not os.path.exists(path):
            print(f"[PortfolioTrainer] Checkpoint not found: {path}")
            return

        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.episode = checkpoint.get('episode', 0)
        self.best_reward = checkpoint.get('best_reward', -float('inf'))
        self.curriculum_phase = checkpoint.get('curriculum_phase', 'A')
        print(f"[PortfolioTrainer] Checkpoint loaded: {path}")


def train_portfolio(
    config: SystemConfig,
    num_episodes: int = 1000
) -> None:
    """
    训练组合模型（便捷函数）

    Args:
        config: SystemConfig 实例
        num_episodes: 训练 episode 数量
    """
    trainer = PortfolioTrainer(config)
    trainer.train(num_episodes)


if __name__ == "__main__":
    # Test
    config = SystemConfig()
    config.portfolio.stock_pool = [
        ("600019", "train"),
        ("600000", "train"),
        ("000001", "train"),
    ]

    trainer = PortfolioTrainer(config)
    print(f"Trainable parameters: {trainer.policy.get_trainable_params()}")
