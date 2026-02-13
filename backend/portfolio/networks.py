"""
PortfolioActorCritic - 组合交易 Actor-Critic 网络

架构: Shared Backbone → Cross-Stock Attention → Actor/Critic Heads
支持课程学习：从单股票模型迁移 backbone 权重
"""

import os
import sys
from typing import Optional, Tuple, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from models.lstm_resnet import LSTMResNet
from models.aux_heads import ReturnPredictionHead


class PortfolioActorCritic(nn.Module):
    """
    组合交易 Actor-Critic 网络

    架构: Shared Backbone → Cross-Stock Attention → Actor/Critic Heads
    """

    def __init__(
        self,
        state_dim: int,
        max_stocks: int = 10,
        hidden_dim: int = 256,
        n_attention_heads: int = 4,
        n_attention_layers: int = 2,
        dropout: float = 0.2,
        return_pred_horizons: Tuple[int, ...] = (1, 5, 10),
        use_return_prediction: bool = False
    ):
        """
        初始化 PortfolioActorCritic

        Args:
            state_dim: 状态特征维度
            max_stocks: 最大股票数量
            hidden_dim: 隐藏层维度
            n_attention_heads: Cross-stock attention 头数
            n_attention_layers: Cross-stock attention 层数
            dropout: Dropout 率
            return_pred_horizons: 收益预测周期
            use_return_prediction: 是否使用收益预测
        """
        super(PortfolioActorCritic, self).__init__()

        self.state_dim = state_dim
        self.max_stocks = max_stocks
        self.hidden_dim = hidden_dim
        self.use_return_prediction = use_return_prediction

        # 1. 共享 Backbone（从单股票模型迁移）
        self.backbone = LSTMResNet(
            input_dim=state_dim,
            output_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_residual_lstm=3,
            num_residual_fc=3,
            dropout=dropout
        )

        # 2. Cross-Stock Attention（新增层，随机初始化）
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_attention_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            batch_first=True
        )
        self.cross_attention = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_attention_layers
        )

        # 3. Actor Head: per-stock weight logit
        self.actor_weight_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)  # (B, N, 1)
        )

        # 现金 logit（可学习参数）
        self.cash_logit = nn.Parameter(torch.zeros(1))

        # 4. Critic Head: 组合级别价值（使用MHV - Multi-Head Value）
        self.critic_value_head = PortfolioValueHead(hidden_dim, num_heads=5)

        # 5. Return Prediction（可选）
        if use_return_prediction:
            self.return_pred_head = ReturnPredictionHead(
                hidden_dim=hidden_dim,
                horizons=return_pred_horizons
            )
        else:
            self.return_pred_head = None

    def forward(self, states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """
        前向传播

        Args:
            states: (B, N, seq_len, features+3) 或 (B, N, seq_len, features)

        Returns:
            Tuple of:
                - weight_logits: (B, N+1) 包含现金
                - value: (B, 1) 组合价值估计（MHV组合值）
                - return_preds: (B, N, num_horizons) 或 None
                - head_values: (B, 5) MHV各头价值估计
        """
        B, N, T, F = states.shape

        # Handle empty stocks (N=0) - all cash position
        if N == 0:
            # Return only cash logits when no stocks are selected
            cash = self.cash_logit.expand(B, 1)  # (B, 1)
            # Dummy value of 0 for all-cash position
            dummy_value = torch.zeros(B, 1, device=states.device)
            _, head_values = self.critic_value_head(torch.zeros(B, self.hidden_dim, device=states.device))
            return cash, dummy_value, None, head_values

        # 1. Per-stock feature extraction (shared backbone)
        # Flatten batch and stock dimensions
        states_flat = states.view(B * N, T, F)  # (B*N, T, F)
        features_flat = self.backbone(states_flat)  # (B*N, hidden_dim)
        features = features_flat.view(B, N, -1)  # (B, N, hidden_dim)

        # 2. Cross-Stock Attention
        attended = self.cross_attention(features)  # (B, N, hidden_dim)

        # 3. Actor: per-stock logits + cash logit
        stock_logits = self.actor_weight_head(attended).squeeze(-1)  # (B, N)
        cash = self.cash_logit.expand(B, 1)  # (B, 1)
        weight_logits = torch.cat([stock_logits, cash], dim=-1)  # (B, N+1)

        # 4. Critic: mean-pool → MHV
        portfolio_feature = attended.mean(dim=1)  # (B, hidden_dim)
        combined_value, head_values = self.critic_value_head(portfolio_feature)  # (B, 1), (B, 5)

        # 5. Return Prediction (optional)
        if self.return_pred_head is not None:
            return_preds = self.return_pred_head(features)  # (B, N, num_horizons)
        else:
            return_preds = None

        return weight_logits, combined_value, return_preds, head_values

    def get_action(self, states: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取动作

        Args:
            states: (B, N, seq_len, features)
            deterministic: 是否确定性采样

        Returns:
            Tuple of (action, log_prob)
        """
        weight_logits, _, _, _ = self.forward(states)

        # Softmax to get weights
        weights = F.softmax(weight_logits, dim=-1)

        if deterministic:
            action = weights
            log_prob = torch.log(weights + 1e-8)
        else:
            # Sample from categorical distribution
            dist = Categorical(logits=weight_logits)
            action_idx = dist.sample()
            log_prob = dist.log_prob(action_idx)

            # Convert to one-hot-ish weights
            action = F.one_hot(action_idx, num_classes=weight_logits.shape[-1]).float()

        return action, log_prob

    def act(self, state: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample action from policy (for PPO agent).

        Args:
            state: State tensor (B, N, seq_len, features)
            deterministic: If True, use softmax weights directly instead of sampling

        Returns:
            Tuple of (action_weights, log_prob, state_value)
        """
        weight_logits, value, _, _ = self.forward(state)

        # Apply softmax to get weights
        weights = F.softmax(weight_logits, dim=-1)  # (B, N+1)

        if deterministic:
            # Use softmax weights directly as action
            action = weights
            # log_prob of deterministic action: sum of log(weights * probabilities)
            # For softmax policy: log_prob = sum(w_i * log(w_i)) under the policy
            dist = Categorical(probs=weights)
            log_prob = dist.entropy()  # Use entropy as surrogate for log_prob in deterministic case
        else:
            # Sample from categorical distribution
            dist = Categorical(logits=weight_logits)
            action_idx = dist.sample()  # (B,)

            # Convert to one-hot weights
            action = F.one_hot(action_idx, num_classes=weight_logits.shape[-1]).float()  # (B, N+1)
            log_prob = dist.log_prob(action_idx)  # (B,)

        return action, log_prob.detach(), value.detach()

    def evaluate(self, states: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        评估动作

        Args:
            states: (B, N, seq_len, features)
            actions: (B, N+1) 动作权重

        Returns:
            Tuple of (log_probs, state_values, entropy)
        """
        weight_logits, value, _, head_values = self.forward(states)

        # Categorical distribution
        dist = Categorical(logits=weight_logits)

        # Get action index from weights (argmax)
        action_idx = actions.argmax(dim=-1)

        log_probs = dist.log_prob(action_idx)
        entropy = dist.entropy()

        return log_probs, value, entropy

    def load_pretrained_backbone(self, checkpoint_path: str) -> None:
        """
        课程学习：从单股票模型迁移 backbone

        Args:
            checkpoint_path: 单股票模型检查点路径
        """
        if not os.path.exists(checkpoint_path):
            print(f"[PortfolioActorCritic] Warning: Checkpoint not found: {checkpoint_path}")
            return

        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')

            # Load backbone weights
            if 'backbone' in checkpoint:
                self.backbone.load_state_dict(checkpoint['backbone'])
                print(f"[PortfolioActorCritic] Loaded backbone from {checkpoint_path}")
            elif 'state_dict' in checkpoint:
                # Try to extract backbone from state_dict
                state_dict = checkpoint['state_dict']
                backbone_dict = {k.replace('lstmResNet.', ''): v
                               for k, v in state_dict.items()
                               if 'lstmResNet' in k}
                if backbone_dict:
                    self.backbone.load_state_dict(backbone_dict)
                    print(f"[PortfolioActorCritic] Loaded backbone from state_dict")
            else:
                print(f"[PortfolioActorCritic] Warning: Could not find backbone in checkpoint")

        except Exception as e:
            print(f"[PortfolioActorCritic] Error loading checkpoint: {e}")

    def save_checkpoint(self, checkpoint_path: str) -> None:
        """
        保存检查点（包含完整策略状态）

        Args:
            checkpoint_path: 检查点保存路径
        """
        checkpoint = {
            'backbone': self.backbone.state_dict(),
            'cross_attention': self.cross_attention.state_dict(),
            'actor_weight_head': self.actor_weight_head.state_dict(),
            'critic_value_head': self.critic_value_head.state_dict(),
            'cash_logit': self.cash_logit.state_dict() if hasattr(self.cash_logit, 'state_dict') else self.cash_logit,
            'state_dim': self.state_dim,
            'max_stocks': self.max_stocks,
            'hidden_dim': self.hidden_dim,
        }
        torch.save(checkpoint, checkpoint_path)
        print(f"[PortfolioActorCritic] Checkpoint saved to {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: str, strict: bool = True) -> bool:
        """
        加载检查点

        Args:
            checkpoint_path: 检查点路径
            strict: 是否严格匹配权重

        Returns:
            bool: 是否成功加载
        """
        if not os.path.exists(checkpoint_path):
            print(f"[PortfolioActorCritic] Warning: Checkpoint not found: {checkpoint_path}")
            return False

        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')

            # Load each component
            errors = []
            for name, module in [('backbone', self.backbone),
                                  ('cross_attention', self.cross_attention),
                                  ('actor_weight_head', self.actor_weight_head),
                                  ('critic_value_head', self.critic_value_head)]:
                if name in checkpoint:
                    try:
                        module.load_state_dict(checkpoint[name], strict=strict)
                    except RuntimeError as e:
                        errors.append(f"{name}: {e}")

            # Handle cash_logit separately (might be a simple tensor)
            if 'cash_logit' in checkpoint:
                try:
                    if hasattr(self.cash_logit, 'load_state_dict'):
                        self.cash_logit.load_state_dict(checkpoint['cash_logit'], strict=strict)
                    else:
                        self.cash_logit.data.copy_(checkpoint['cash_logit'])
                except Exception:
                    pass

            if errors:
                self._partial_load_warning = True
                print(f"[PortfolioActorCritic] WARNING: Partial checkpoint loaded with mismatches:")
                for err in errors:
                    print(f"  - {err}")
            else:
                print(f"[PortfolioActorCritic] Checkpoint loaded from {checkpoint_path}")

            return True

        except Exception as e:
            print(f"[PortfolioActorCritic] Error loading checkpoint: {e}")
            return False

    def freeze_backbone(self) -> None:
        """冻结 backbone 参数（课程学习前期）"""
        for param in self.backbone.parameters():
            param.requires_grad = False
        print("[PortfolioActorCritic] Backbone frozen")

    def unfreeze_backbone(self) -> None:
        """解冻 backbone 参数（课程学习后期 fine-tune）"""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("[PortfolioActorCritic] Backbone unfrozen")

    def get_trainable_params(self) -> Dict[str, int]:
        """
        获取可训练参数统计

        Returns:
            参数字典
        """
        backbone_params = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        attention_params = sum(p.numel() for p in self.cross_attention.parameters() if p.requires_grad)
        actor_params = sum(p.numel() for p in self.actor_weight_head.parameters() if p.requires_grad)
        critic_params = sum(p.numel() for p in self.critic_value_head.parameters() if p.requires_grad)

        return {
            'backbone': backbone_params,
            'cross_attention': attention_params,
            'actor': actor_params,
            'critic': critic_params,
            'total': backbone_params + attention_params + actor_params + critic_params
        }


class PortfolioValueHead(nn.Module):
    """
    组合价值头（MHV - Multi-Head Value）

    5 个价值头对应 5 个奖励组件
    """

    def __init__(self, hidden_dim: int, num_heads: int = 5):
        """
        初始化

        Args:
            hidden_dim: 隐藏层维度
            num_heads: 价值头数量
        """
        super(PortfolioValueHead, self).__init__()

        self.num_heads = num_heads

        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 1)
            )
            for _ in range(num_heads)
        ])

        # Head weights for combining
        self.head_weights = nn.Parameter(torch.ones(num_heads))

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            features: (B, hidden_dim)

        Returns:
            Tuple of (combined_value, head_values)
        """
        head_values = torch.stack([head(features) for head in self.heads], dim=1)  # (B, num_heads, 1)

        # Weighted combination
        weights = F.softmax(self.head_weights, dim=0)
        combined = (head_values.squeeze(-1) * weights).sum(dim=1, keepdim=True)  # (B, 1)

        return combined, head_values.squeeze(-1)  # (B, 1), (B, num_heads)
