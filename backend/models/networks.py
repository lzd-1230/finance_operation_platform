"""
Policy and Value networks for Actor-Critic methods.
"""

import os
import sys
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.lstm_resnet import LSTMResNet


class PolicyNetwork(nn.Module):
    """Policy network (Actor) for action selection."""

    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_residual_lstm: int = 3,
        num_residual_fc: int = 3,
        dropout: float = 0.2,
    ):
        """
        Initialize policy network.

        Args:
            input_dim: Input feature dimension
            action_dim: Number of discrete actions
            hidden_dim: Hidden layer dimension
            num_residual_lstm: Number of residual LSTM layers
            num_residual_fc: Number of residual FC blocks
            dropout: Dropout rate
        """
        super(PolicyNetwork, self).__init__()
        self.lstmResNet = LSTMResNet(
            input_dim=input_dim,
            output_dim=action_dim,
            hidden_dim=hidden_dim,
            num_residual_lstm=num_residual_lstm,
            num_residual_fc=num_residual_fc,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: State tensor of shape (batch, seq_len, input_dim)

        Returns:
            Action probabilities of shape (batch, action_dim)
        """
        x = self.lstmResNet(x)
        logits = torch.nn.functional.softmax(x, dim=-1)
        return logits


class ValueNetwork(nn.Module):
    """Value network (Critic) for state value estimation."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_residual_lstm: int = 3,
        num_residual_fc: int = 3,
        dropout: float = 0.2,
    ):
        """
        Initialize value network.

        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            num_residual_lstm: Number of residual LSTM layers
            num_residual_fc: Number of residual FC blocks
            dropout: Dropout rate
        """
        super(ValueNetwork, self).__init__()
        self.lstmResNet = LSTMResNet(
            input_dim=input_dim,
            output_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_residual_lstm=num_residual_lstm,
            num_residual_fc=num_residual_fc,
            dropout=dropout,
        )
        self.fcOut = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: State tensor of shape (batch, seq_len, input_dim)

        Returns:
            State value of shape (batch, 1)
        """
        x = self.lstmResNet(x)
        value = self.fcOut(x)
        return value


class ActorCritic(nn.Module):
    """
    Combined Actor-Critic network.
    Shares feature extraction while having separate heads for policy and value.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_residual_lstm: int = 3,
        num_residual_fc: int = 3,
        dropout: float = 0.2,
        use_simple: bool = False,
    ):
        """
        Initialize Actor-Critic network.

        Args:
            state_dim: State/input dimension
            action_dim: Number of discrete actions
            hidden_dim: Hidden layer dimension
            num_residual_lstm: Number of residual LSTM layers
            num_residual_fc: Number of residual FC blocks
            dropout: Dropout rate
            use_simple: Use simple MLP instead of LSTM-ResNet
        """
        super(ActorCritic, self).__init__()

        if use_simple:
            # Simple MLP architecture for testing
            self.actor = nn.Sequential(
                nn.Linear(state_dim, 64),
                nn.Tanh(),
                nn.Linear(64, 64),
                nn.Tanh(),
                nn.Linear(64, action_dim),
                nn.Softmax(dim=-1),
            )
            self.critic = nn.Sequential(
                nn.Linear(state_dim, 64),
                nn.Tanh(),
                nn.Linear(64, 64),
                nn.Tanh(),
                nn.Linear(64, 1),
            )
        else:
            # Full LSTM-ResNet architecture
            self.actor = PolicyNetwork(
                state_dim,
                action_dim,
                hidden_dim=hidden_dim,
                num_residual_lstm=num_residual_lstm,
                num_residual_fc=num_residual_fc,
                dropout=dropout,
            )
            self.critic = ValueNetwork(
                state_dim,
                hidden_dim=hidden_dim,
                num_residual_lstm=num_residual_lstm,
                num_residual_fc=num_residual_fc,
                dropout=dropout,
            )

    def act(self, state: torch.Tensor, deterministic: bool = False):
        """
        Sample action from policy.

        Args:
            state: State tensor
            deterministic: If True, use argmax instead of sampling for consistent results

        Returns:
            Tuple of (action, log_prob, state_value)
        """
        action_probs = self.actor(state)
        dist = Categorical(action_probs)

        if deterministic:
            # Use greedy action selection for deterministic results (backtest/evaluation)
            action = action_probs.argmax(dim=-1)
        else:
            # Sample for exploration (training)
            action = dist.sample()

        action_logprob = dist.log_prob(action)
        state_val = self.critic(state)

        return action.detach(), action_logprob.detach(), state_val.detach()

    def evaluate(self, state: torch.Tensor, action: torch.Tensor):
        """
        Evaluate action under current policy.

        Args:
            state: State tensor
            action: Action tensor

        Returns:
            Tuple of (log_prob, state_value, entropy)
        """
        action_probs = self.actor(state)
        dist = Categorical(action_probs)
        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        state_values = self.critic(state)

        return action_logprobs, state_values, dist_entropy


class SimpleActorCritic(nn.Module):
    """Simple MLP-based Actor-Critic for quick testing."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        super(SimpleActorCritic, self).__init__()

        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1),
        )

        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def act(self, state: torch.Tensor):
        action_probs = self.actor(state)
        dist = Categorical(action_probs)
        action = dist.sample()
        action_logprob = dist.log_prob(action)
        state_val = self.critic(state)
        return action.detach(), action_logprob.detach(), state_val.detach()

    def evaluate(self, state: torch.Tensor, action: torch.Tensor):
        action_probs = self.actor(state)
        dist = Categorical(action_probs)
        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        state_values = self.critic(state)
        return action_logprobs, state_values, dist_entropy


class ContinuousActorCritic(nn.Module):
    """
    Actor-Critic network for continuous action space.
    Outputs a single continuous action in [-1, 1].
    Supports multiple backbone architectures.

    Architecture: 完全分离的 Actor 和 Critic 网络
    - Actor: 独立的 backbone + mean head + log_std
    - Critic: 独立的 backbone + value head(s)
    回测时只需加载 Actor 参数。

    Multi-Head Value (MHV) Support:
    When num_value_heads > 1, the critic outputs multiple value predictions,
    one for each weighted reward component. The scalar value is the sum of
    those heads, matching the scalar reward used by PPO.

    Return Prediction Auxiliary Task:
    When use_return_prediction=True, adds a ReturnPredictionHead for
    multi-horizon return prediction as an auxiliary supervised signal.
    """

    def __init__(
        self,
        state_dim: int,
        hidden_dim: int = 256,
        num_residual_lstm: int = 3,
        num_residual_fc: int = 3,
        dropout: float = 0.2,
        init_log_std: float = -2.0,
        architecture: str = "lstm_base",
        seq_len: int = 10,
        n_heads: int = 8,
        d_ff: int = 512,
        e_layers: int = 3,
        num_value_heads: int = 1,
        value_head_weights: tuple = None,
        # 收益率预测辅助任务参数
        use_return_prediction: bool = False,
        return_pred_horizons: tuple = (20, -20),
        return_pred_dropout: float = 0.1,
        return_pred_target_mode: str = "direction_value",
    ):
        """
        Initialize Continuous Actor-Critic network.

        Args:
            state_dim: State/input dimension
            hidden_dim: Hidden layer dimension
            num_residual_lstm: Number of residual LSTM layers (LSTM-Base)
            num_residual_fc: Number of residual FC blocks (LSTM-Base)
            dropout: Dropout rate
            init_log_std: Initial log standard deviation
            architecture: "lstm_base" or "itransformer"
            seq_len: Sequence length (iTransformer)
            n_heads: Number of attention heads (iTransformer)
            d_ff: Feed-forward dimension (iTransformer)
            e_layers: Number of encoder layers (iTransformer)
            num_value_heads: Number of value heads for MHV (default 1 = single head)
            value_head_weights: Deprecated compatibility field. Reward vectors
                are already weighted, so MHV scalar value is the sum of heads.
        """
        super(ContinuousActorCritic, self).__init__()

        self.architecture = architecture

        # ==================== MHV Configuration ====================
        self.num_value_heads = num_value_heads
        self.value_head_weights = value_head_weights or tuple([1.0] * num_value_heads)
        # Register weights as buffer for device compatibility
        self._value_head_weights_tensor = None  # Lazy initialization

        # ==================== Actor (独立 backbone) ====================
        if architecture == "itransformer":
            from models.itransformer import iTransformerBackbone

            self.actor_backbone = iTransformerBackbone(
                input_dim=state_dim,
                output_dim=hidden_dim,
                seq_len=seq_len,
                d_model=hidden_dim,
                n_heads=n_heads,
                e_layers=e_layers,
                d_ff=d_ff,
                dropout=dropout,
            )
        else:  # Default: lstm_base
            self.actor_backbone = LSTMResNet(
                input_dim=state_dim,
                output_dim=hidden_dim,
                hidden_dim=hidden_dim,
                num_residual_lstm=num_residual_lstm,
                num_residual_fc=num_residual_fc,
                dropout=dropout,
            )

        # Actor head: outputs mean of Gaussian
        self.actor_mean_head = nn.Linear(hidden_dim, 1)

        # Learnable log standard deviation with bounds to prevent exploration collapse
        self.log_std = nn.Parameter(torch.ones(1) * init_log_std)
        self.min_log_std = -3.0  # min std = exp(-3) ≈ 0.050
        self.max_log_std = 0.5   # max std = exp(0.5) ≈ 1.65, allow wider exploration

        # ==================== Critic (独立 backbone) ====================
        if architecture == "itransformer":
            from models.itransformer import iTransformerBackbone

            self.critic_backbone = iTransformerBackbone(
                input_dim=state_dim,
                output_dim=hidden_dim,
                seq_len=seq_len,
                d_model=hidden_dim,
                n_heads=n_heads,
                e_layers=e_layers,
                dropout=dropout,
            )
        else:  # Default: lstm_base
            self.critic_backbone = LSTMResNet(
                input_dim=state_dim,
                output_dim=hidden_dim,
                hidden_dim=hidden_dim,
                num_residual_lstm=num_residual_lstm,
                num_residual_fc=num_residual_fc,
                dropout=dropout,
            )

        # ==================== Critic Value Head(s) ====================
        # Multi-Head Value (MHV): Each head predicts value for one reward component
        # This reduces variance by allowing specialization
        if num_value_heads > 1:
            # MHV mode: Multiple heads with independent hidden layers
            self.critic_value_heads = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim // 2),
                        nn.ReLU(),
                        nn.Linear(hidden_dim // 2, 1),
                    )
                    for _ in range(num_value_heads)
                ]
            )
            self.critic_value_head = None  # Not used in MHV mode
        else:
            # Single head mode (original behavior)
            self.critic_value_head = nn.Linear(hidden_dim, 1)
            self.critic_value_heads = None

        # ==================== Return Prediction Head (Auxiliary Task) ====================
        self.use_return_prediction = use_return_prediction
        self.return_pred_horizons = return_pred_horizons
        self.return_pred_target_mode = str(return_pred_target_mode or "threshold_binary").lower()
        if use_return_prediction:
            from models.aux_heads import ReturnPredictionHead

            self.return_pred_head = ReturnPredictionHead(
                hidden_dim=hidden_dim,
                horizons=return_pred_horizons,
                dropout=return_pred_dropout,
                target_mode=self.return_pred_target_mode,
            )
        else:
            self.return_pred_head = None

    def actor_forward(self, state: torch.Tensor) -> tuple:
        """Actor forward pass: 提取特征并计算 action distribution parameters."""
        features = self.actor_backbone(state)
        mean = torch.tanh(self.actor_mean_head(features))
        clamped_log_std = torch.clamp(self.log_std, self.min_log_std, self.max_log_std)
        std = clamped_log_std.exp().expand_as(mean)
        return features, mean, std

    def critic_forward(self, state: torch.Tensor) -> torch.Tensor:
        """Critic forward pass: 提取特征并计算 state value.

        For MHV mode, returns the weighted sum of all head values.
        For single head mode, returns the single value prediction.
        """
        features = self.critic_backbone(state)

        if self.num_value_heads > 1 and self.critic_value_heads is not None:
            # MHV mode: compute weighted sum of head values
            total_value, _ = self.get_multi_head_value(state, features=features)
            return total_value
        else:
            # Single head mode
            value = self.critic_value_head(features)
            return value

    def get_multi_head_value(self, state: torch.Tensor, features: torch.Tensor = None):
        """
        Get values from all heads and compute weighted sum.

        Args:
            state: State tensor [batch, seq_len, state_dim]
            features: Optional pre-computed features from critic_backbone

        Returns:
            Tuple of (total_value, head_values)
            - total_value: Weighted sum [batch, 1]
            - head_values: Individual head outputs [batch, num_heads]
        """
        if features is None:
            features = self.critic_backbone(state)

        if self.num_value_heads > 1 and self.critic_value_heads is not None:
            # Get values from each head
            head_values = [head(features) for head in self.critic_value_heads]
            head_values = torch.cat(head_values, dim=-1)  # [batch, num_heads]

            # reward_vector components are already weighted and sum to scalar
            # reward, so the critic's total value must be the sum of heads.
            total_value = head_values.sum(dim=-1, keepdim=True)

            return total_value, head_values
        else:
            # Single head mode: return single value as both total and head value
            value = self.critic_value_head(features)
            return value, value

    def predict_returns(self, state: torch.Tensor, detach_backbone: bool = False) -> torch.Tensor:
        """
        预测未来收益率是否超过阈值的 logits (辅助任务)

        使用actor的backbone提取特征，然后通过return_pred_head预测。
        Stage2 RL 可选择 detach_backbone，使分类辅助任务只校准预测头，
        避免监督分类梯度干扰 PPO actor 表征。

        Args:
            state: 状态张量 [batch, seq_len, state_dim]

        Returns:
            预测的分类logits [batch, num_horizons]，如果未启用则返回None
        """
        if self.return_pred_head is None:
            return None
        features = self.actor_backbone(state)
        if detach_backbone:
            features = features.detach()
        return self.return_pred_head(features)

    def get_pretrained_components(self) -> dict:
        """
        获取可迁移的预训练组件 (用于课程学习)

        这些组件可以从单股票模型迁移到多股票模型：
        - actor_backbone: 股票特征编码器
        - return_pred_head: 收益率预测头

        Returns:
            Dict[str, nn.Module]: 可迁移的组件字典
        """
        components = {
            "actor_backbone": self.actor_backbone,
            "critic_backbone": self.critic_backbone,
        }
        if self.return_pred_head is not None:
            components["return_pred_head"] = self.return_pred_head
        return components

    def get_action_mean_std(self, state: torch.Tensor):
        """Get action distribution parameters."""
        _, mean, std = self.actor_forward(state)
        return mean, std

    def act(self, state: torch.Tensor, deterministic: bool = False):
        """
        Sample action from policy.

        Args:
            state: State tensor
            deterministic: If True, use mean action without sampling

        Returns:
            Tuple of (action, log_prob, state_value)
        """
        # Actor forward
        _, mean, std = self.actor_forward(state)

        dist = Normal(mean, std)

        if deterministic:
            z = mean
        else:
            # tanh-squashed Normal: naturally maps samples into (-1, 1)
            z = dist.sample()
        action = torch.tanh(z)

        # Correct log_prob with tanh correction.
        log_prob = dist.log_prob(z) - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1) if log_prob.dim() > 1 else log_prob

        # Critic forward
        state_value = self.critic_forward(state)

        return action.detach(), log_prob.detach(), state_value.detach()

    def evaluate(self, state: torch.Tensor, action: torch.Tensor):
        """
        Evaluate action under current policy.

        Args:
            state: State tensor
            action: Action tensor (continuous values)

        Returns:
            Tuple of (log_prob, state_value, entropy)
        """
        # Actor forward
        _, mean, std = self.actor_forward(state)

        # Ensure action has correct shape for log_prob
        if action.dim() == 1:
            action = action.unsqueeze(-1)

        # Recover pre-squash action z = atanh(action) for tanh-squashed Normal.
        z = torch.log((1 + action) / (1 - action + 1e-6)) / 2
        z = z.clamp(-5.0, 5.0)

        dist = Normal(mean, std)
        log_prob = dist.log_prob(z) - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1) if log_prob.dim() > 1 else log_prob
        entropy = dist.entropy().sum(dim=-1)

        # Critic forward
        state_value = self.critic_forward(state)

        return log_prob, state_value, entropy

    # ==================== 辅助方法：保存/加载 ====================

    def actor_state_dict(self) -> dict:
        """
        返回 actor 的 state_dict（用于只保存 actor）。
        用于回测时只加载 actor 参数。
        """
        state_dict = {
            "actor_backbone": self.actor_backbone.state_dict(),
            "actor_mean_head": self.actor_mean_head.state_dict(),
            "log_std": self.log_std.data.clone(),
        }
        if self.return_pred_head is not None:
            state_dict["return_pred_head"] = self.return_pred_head.state_dict()
        return state_dict

    def critic_state_dict(self) -> dict:
        """
        返回 critic 的 state_dict。
        支持 MHV 多头模式和单头模式。
        """
        state_dict = {
            "critic_backbone": self.critic_backbone.state_dict(),
            "num_value_heads": self.num_value_heads,
            "value_head_weights": self.value_head_weights,
        }

        if self.num_value_heads > 1 and self.critic_value_heads is not None:
            # MHV mode: save all heads
            state_dict["critic_value_heads"] = self.critic_value_heads.state_dict()
        else:
            # Single head mode
            state_dict["critic_value_head"] = self.critic_value_head.state_dict()

        return state_dict

    def load_actor_state_dict(
        self,
        state_dict: dict,
        strict: bool = True,
        reset_return_pred_head: bool = False,
    ) -> None:
        """
        只加载 actor 参数。
        用于回测时只加载 actor。
        使用 strict=False 支持特征维度变化（新旧检查点兼容）。
        手动处理尺寸不匹配问题（PyTorch的strict=False不处理尺寸不匹配）。
        """
        # 加载 backbone - 使用严格的 strict=False 并手动处理尺寸不匹配
        backbone_sd = state_dict.get("actor_backbone", {})
        current_backbone_sd = self.actor_backbone.state_dict()

        # 过滤出不匹配的键（尺寸不同的键）
        filtered_backbone_sd = {}
        for key in backbone_sd:
            if key in current_backbone_sd:
                if backbone_sd[key].shape == current_backbone_sd[key].shape:
                    filtered_backbone_sd[key] = backbone_sd[key]
        if filtered_backbone_sd:
            self.actor_backbone.load_state_dict(filtered_backbone_sd, strict=False)

        # 加载 mean head
        mean_head_sd = state_dict.get("actor_mean_head", {})
        current_mean_head_sd = self.actor_mean_head.state_dict()

        filtered_mean_head_sd = {}
        for key in mean_head_sd:
            if key in current_mean_head_sd:
                if mean_head_sd[key].shape == current_mean_head_sd[key].shape:
                    filtered_mean_head_sd[key] = mean_head_sd[key]
        if filtered_mean_head_sd:
            self.actor_mean_head.load_state_dict(filtered_mean_head_sd, strict=False)

        # 加载 log_std
        if "log_std" in state_dict and "log_std" in dir(self):
            self.log_std.data = state_dict["log_std"]

        # 加载收益率分类头。可选择跳过，用于复用 backbone/策略权重但重新训练分类头。
        if (
            self.return_pred_head is not None
            and "return_pred_head" in state_dict
            and not reset_return_pred_head
        ):
            return_head_sd = state_dict.get("return_pred_head", {})
            current_return_head_sd = self.return_pred_head.state_dict()
            filtered_return_head_sd = {}
            for key in return_head_sd:
                if key in current_return_head_sd:
                    if return_head_sd[key].shape == current_return_head_sd[key].shape:
                        filtered_return_head_sd[key] = return_head_sd[key]
            if filtered_return_head_sd:
                self.return_pred_head.load_state_dict(
                    filtered_return_head_sd, strict=False
                )

    def load_critic_state_dict(self, state_dict: dict, strict: bool = True) -> None:
        """
        只加载 critic 参数。
        支持 MHV 多头模式和单头模式。
        兼容旧版本 checkpoint（无 MHV 信息）。
        使用 strict=False 支持特征维度变化（新旧检查点兼容）。
        手动处理尺寸不匹配问题（PyTorch的strict=False不处理尺寸不匹配）。
        """
        # 加载 critic backbone - 手动处理尺寸不匹配
        critic_backbone_sd = state_dict.get("critic_backbone", {})
        current_critic_backbone_sd = self.critic_backbone.state_dict()

        filtered_critic_backbone_sd = {}
        for key in critic_backbone_sd:
            if key in current_critic_backbone_sd:
                if (
                    critic_backbone_sd[key].shape
                    == current_critic_backbone_sd[key].shape
                ):
                    filtered_critic_backbone_sd[key] = critic_backbone_sd[key]
        if filtered_critic_backbone_sd:
            self.critic_backbone.load_state_dict(
                filtered_critic_backbone_sd, strict=False
            )

        # Check if checkpoint has MHV info
        saved_num_heads = state_dict.get("num_value_heads", 1)

        if saved_num_heads > 1 and "critic_value_heads" in state_dict:
            # Loading MHV checkpoint
            if self.num_value_heads > 1 and self.critic_value_heads is not None:
                value_heads_sd = state_dict["critic_value_heads"]
                current_value_heads_sd = self.critic_value_heads.state_dict()

                filtered_value_heads_sd = {}
                for key in value_heads_sd:
                    if key in current_value_heads_sd:
                        if (
                            value_heads_sd[key].shape
                            == current_value_heads_sd[key].shape
                        ):
                            filtered_value_heads_sd[key] = value_heads_sd[key]
                if filtered_value_heads_sd:
                    self.critic_value_heads.load_state_dict(
                        filtered_value_heads_sd, strict=False
                    )
            else:
                print(
                    f"[Warning] Checkpoint has {saved_num_heads} heads but model has {self.num_value_heads}. Skipping head weights."
                )
        elif "critic_value_head" in state_dict:
            # Loading single-head checkpoint
            if self.critic_value_head is not None:
                value_head_sd = state_dict["critic_value_head"]
                current_value_head_sd = self.critic_value_head.state_dict()

                filtered_value_head_sd = {}
                for key in value_head_sd:
                    if key in current_value_head_sd:
                        if value_head_sd[key].shape == current_value_head_sd[key].shape:
                            filtered_value_head_sd[key] = value_head_sd[key]
                if filtered_value_head_sd:
                    self.critic_value_head.load_state_dict(
                        filtered_value_head_sd, strict=False
                    )
            else:
                print(
                    f"[Warning] Checkpoint has single head but model has {self.num_value_heads} heads. Skipping head weights."
                )

    def get_actor_parameters(self):
        """返回 actor 的参数列表（用于优化器）。"""
        params = (
            list(self.actor_backbone.parameters())
            + list(self.actor_mean_head.parameters())
            + [self.log_std]
        )
        # 添加预测头参数到 actor 优化器
        if self.return_pred_head is not None:
            params += list(self.return_pred_head.parameters())
        return params

    def get_critic_parameters(self):
        """返回 critic 的参数列表（用于优化器）。"""
        if self.num_value_heads > 1 and self.critic_value_heads is not None:
            # MHV mode: include all head parameters
            return list(self.critic_backbone.parameters()) + list(
                self.critic_value_heads.parameters()
            )
        else:
            # Single head mode
            return list(self.critic_backbone.parameters()) + list(
                self.critic_value_head.parameters()
            )


if __name__ == "__main__":
    # Test networks
    batch_size = 4
    seq_length = 10
    state_dim = 6
    action_dim = 21

    # Test ActorCritic
    model = ActorCritic(state_dim, action_dim, hidden_dim=256)

    state = torch.randn(batch_size, seq_length, state_dim)
    action, log_prob, value = model.act(state)

    print(f"Action shape: {action.shape}")
    print(f"Log prob shape: {log_prob.shape}")
    print(f"Value shape: {value.shape}")

    # Test evaluate
    log_probs, values, entropy = model.evaluate(state, action)
    print(f"Evaluate log_probs shape: {log_probs.shape}")
    print(f"Entropy shape: {entropy.shape}")
