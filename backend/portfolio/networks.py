import os
import sys
import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from models.itransformer import iTransformerBackbone
from models.aux_heads import ReturnPredictionHead


class PortfolioValueHead(nn.Module):
    """Scalar value estimator for the simplified portfolio reward."""

    def __init__(self, hidden_dim: int, num_heads: int = 5):
        super().__init__()
        self.value = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.value(features)


class PortfolioActorCritic(nn.Module):
    """
    组合交易 Actor-Critic 网络

    架构: Shared Backbone → Cross-Stock Attention → Actor/Critic Heads
    """

    def __init__(
        self,
        state_dim: int,
        max_stocks: int = 10,
        action_dim: Optional[int] = None,
        hidden_dim: int = 256,
        n_attention_heads: int = 4,
        n_attention_layers: int = 2,
        dropout: float = 0.2,
        return_pred_horizons: Tuple[int, ...] = (1, 5, 10),
        use_return_prediction: bool = False,
        seq_length: int = 10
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
            return_pred_horizons: 收益预测时间范围
            use_return_prediction: 是否使用收益预测
        """
        super().__init__()
        self.state_dim = state_dim
        self.max_stocks = max_stocks
        self.action_dim = action_dim if action_dim is not None else max_stocks
        self.hidden_dim = hidden_dim
        self.n_attention_heads = n_attention_heads
        self.n_attention_layers = n_attention_layers
        self.dropout = dropout
        self.return_pred_horizons = return_pred_horizons
        self.use_return_prediction = use_return_prediction

        # 初始化网络组件
        self.backbone = iTransformerBackbone(
            input_dim=state_dim,
            output_dim=hidden_dim,
            seq_len=seq_length,
            d_model=hidden_dim,
            n_heads=8,
            e_layers=3,
            d_ff=hidden_dim * 2,
            dropout=dropout,
        )
        self.cross_attention = nn.ModuleList([
            nn.TransformerEncoderLayer(
                hidden_dim, n_attention_heads,
                dim_feedforward=hidden_dim * 4, dropout=dropout,
                batch_first=True
            ) for _ in range(n_attention_layers)
        ])
        # Per-stock actor head: input is per-stock feature (hidden_dim), output is 1 logit per stock
        self.actor_weight_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)  # 1 logit per stock (applied independently to each stock)
        )
        self.critic_value_head = PortfolioValueHead(hidden_dim, num_heads=5)
        self.return_prediction_head = (
            ReturnPredictionHead(hidden_dim, return_pred_horizons, dropout=dropout)
            if use_return_prediction else None
        )
        self.cash_logit = nn.Linear(hidden_dim, 1)

    def forward(self, states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            states: [batch, seq_len, features] 或 [batch, stocks, seq_len, features]

        Returns:
            weight_logits: 完整动作 logits [batch, num_stocks + 1]，最后一维是现金
            critic_values: 组合价值估计 [batch, 1]
            return_preds: 可选收益预测 logits [batch, num_stocks, horizons] 或 None
            head_values: 始终为 None；旧 MHV 头已移除
        """
        if states.dim() == 4:
            # Portfolio 模式: [B, N, T, F] → flatten 给 backbone，再跨股票聚合
            B, N, T, F = states.shape
            if N == 0:
                pooled = torch.zeros(B, self.hidden_dim, device=states.device, dtype=states.dtype)
                cash_logits = self.cash_logit(pooled)
                critic_values = self.critic_value_head(pooled)
                return_preds = (
                    states.new_zeros(B, 0, len(self.return_pred_horizons))
                    if self.return_prediction_head is not None else None
                )
                return cash_logits, critic_values, return_preds, None

            flat = states.reshape(B * N, T, F)       # [B*N, T, F]
            backbone_out = self.backbone(flat)         # [B*N, hidden_dim]
            backbone_out = backbone_out.reshape(B, N, -1)  # [B, N, hidden_dim]

            # Cross-stock attention 在 N 维度做聚合
            x = backbone_out  # [B, N, hidden_dim]
            for layer in self.cross_attention:
                x = layer(x)  # [B, N, hidden_dim]

            # (P1-2) Per-stock actor head: keep stock dimension, apply head independently
            batch_size, num_stocks, feat_dim = x.shape
            x_flat = x.reshape(batch_size * num_stocks, feat_dim)
            weight_logits_flat = self.actor_weight_head(x_flat)  # (B*N, 1)
            actor_logits = weight_logits_flat.reshape(batch_size, num_stocks)  # (B, N)

            return_preds = self.return_prediction_head(x) if self.return_prediction_head is not None else None

            # Critic head — use mean-pooled representation for global value estimate
            x_pooled = x.mean(dim=1)  # [B, hidden_dim]
            critic_values = self.critic_value_head(x_pooled)

            # Cash logit — use mean-pooled representation for cash allocation
            cash_logits = self.cash_logit(x_pooled)  # [batch, 1]
            weight_logits = torch.cat([actor_logits, cash_logits], dim=-1)

        elif states.dim() == 3:
            # 单股票模式: [B, T, F]
            backbone_out = self.backbone(states)  # [B, hidden_dim]
            x = backbone_out.unsqueeze(1)  # [B, 1, hidden_dim]
            for layer in self.cross_attention:
                x = layer(x)
            x = x.squeeze(1)  # [B, hidden_dim]

            # Actor head: single stock, output (B, 1)
            actor_logits = self.actor_weight_head(x)  # (B, 1)
            return_preds = (
                self.return_prediction_head(x).unsqueeze(1)
                if self.return_prediction_head is not None else None
            )

            # Critic head — always output (batch, 1)
            critic_values = self.critic_value_head(x)

            # Cash logit
            cash_logits = self.cash_logit(x)  # [batch, 1]
            weight_logits = torch.cat([actor_logits, cash_logits], dim=-1)
        else:
            raise ValueError(f"Unexpected states dim: {states.dim()}, shape: {states.shape}")

        return weight_logits, critic_values, return_preds, None

    def _load_compatible_state_dict(self, module: nn.Module, state_dict: Dict, strict: bool = False) -> Tuple[list, list, list]:
        """Load only matching-shape tensors so old MHV critics can be safely skipped."""
        if strict:
            missing, unexpected = module.load_state_dict(state_dict, strict=True)
            return list(missing), list(unexpected), []

        current = module.state_dict()
        compatible = {
            key: value
            for key, value in state_dict.items()
            if key in current and hasattr(value, "shape") and tuple(value.shape) == tuple(current[key].shape)
        }
        skipped = [key for key in state_dict.keys() if key not in compatible]
        missing, unexpected = module.load_state_dict(compatible, strict=False)
        return list(missing), list(unexpected), skipped

    def act(self, states: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample or choose a normalized portfolio action from complete logits."""
        weight_logits, value, _, _ = self.forward(states)
        weights = torch.softmax(weight_logits, dim=-1)
        if deterministic:
            log_prob = torch.zeros(weight_logits.shape[0], device=weight_logits.device, dtype=weight_logits.dtype)
            return weights, log_prob, value

        concentration = (weights * 20.0).clamp(min=1e-3)
        dist = torch.distributions.Dirichlet(concentration)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value

    def load_checkpoint(self, checkpoint_path: str, strict: bool = False) -> bool:
        """
        加载checkpoint

        Args:
            checkpoint_path: checkpoint路径
            strict: 是否严格加载

        Returns:
            bool: 是否成功
        """
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')

            self._partial_load_warning = False

            # 处理单股票 checkpoint 格式
            if isinstance(checkpoint, dict) and 'actor_state_dict' in checkpoint:
                # 单股票RL格式: 提取 actor backbone 权重
                actor_sd = checkpoint['actor_state_dict']
                converted = {}
                if 'actor_backbone' in actor_sd:
                    converted['backbone'] = actor_sd['actor_backbone']
                # actor_mean_head 不能直接映射到 actor_weight_head（维度不同），跳过
                checkpoint = converted
            elif isinstance(checkpoint, dict) and 'policy_state_dict' in checkpoint:
                checkpoint = checkpoint['policy_state_dict']

            if isinstance(checkpoint, dict) and isinstance(checkpoint.get('backbone'), dict):
                modules = {
                    'backbone': self.backbone,
                    'cross_attention': self.cross_attention,
                    'actor_weight_head': self.actor_weight_head,
                    'critic_value_head': self.critic_value_head,
                    'cash_logit': self.cash_logit,
                }
                if self.return_prediction_head is not None:
                    modules['return_prediction_head'] = self.return_prediction_head

                for name, module in modules.items():
                    state_dict = checkpoint.get(name)
                    if state_dict:
                        missing, unexpected, skipped = self._load_compatible_state_dict(module, state_dict, strict=strict)
                        if missing or unexpected or skipped:
                            self._partial_load_warning = True
                self._loaded_optimizer_state = checkpoint.get('optimizer_state_dict', None)
                return True

            # 加载backbone
            backbone_keys = [k for k in checkpoint.keys() if k.startswith('backbone.')]
            if backbone_keys:
                backbone_dict = {k[len('backbone.'):]: v for k, v in checkpoint.items() if k.startswith('backbone.')}
                missing, unexpected, skipped = self._load_compatible_state_dict(self.backbone, backbone_dict, strict=strict)
                if missing or unexpected or skipped:
                    self._partial_load_warning = True

            # 加载cross_attention
            cross_attention_keys = [k for k in checkpoint.keys() if k.startswith('cross_attention.')]
            if cross_attention_keys:
                cross_attention_dict = {k[len('cross_attention.'):]: v for k, v in checkpoint.items() if k.startswith('cross_attention.')}
                missing, unexpected, skipped = self._load_compatible_state_dict(self.cross_attention, cross_attention_dict, strict=strict)
                if missing or unexpected or skipped:
                    self._partial_load_warning = True

            # 加载actor_weight_head
            actor_keys = [k for k in checkpoint.keys() if k.startswith('actor_weight_head.')]
            if actor_keys:
                actor_dict = {k[len('actor_weight_head.'):]: v for k, v in checkpoint.items() if k.startswith('actor_weight_head.')}
                missing, unexpected, skipped = self._load_compatible_state_dict(self.actor_weight_head, actor_dict, strict=strict)
                if missing or unexpected or skipped:
                    self._partial_load_warning = True

            # 加载critic_value_head
            critic_keys = [k for k in checkpoint.keys() if k.startswith('critic_value_head.')]
            if critic_keys:
                critic_dict = {k[len('critic_value_head.'):]: v for k, v in checkpoint.items() if k.startswith('critic_value_head.')}
                missing, unexpected, skipped = self._load_compatible_state_dict(self.critic_value_head, critic_dict, strict=strict)
                if missing or unexpected or skipped:
                    self._partial_load_warning = True

            return_pred_keys = [k for k in checkpoint.keys() if k.startswith('return_prediction_head.')]
            if return_pred_keys and self.return_prediction_head is not None:
                return_pred_dict = {
                    k[len('return_prediction_head.'):]: v
                    for k, v in checkpoint.items()
                    if k.startswith('return_prediction_head.')
                }
                missing, unexpected, skipped = self._load_compatible_state_dict(self.return_prediction_head, return_pred_dict, strict=strict)
                if missing or unexpected or skipped:
                    self._partial_load_warning = True

            # 加载cash_logit
            cash_keys = [k for k in checkpoint.keys() if k.startswith('cash_logit.')]
            if cash_keys:
                cash_dict = {k[len('cash_logit.'):]: v for k, v in checkpoint.items() if k.startswith('cash_logit.')}
                missing, unexpected, skipped = self._load_compatible_state_dict(self.cash_logit, cash_dict, strict=strict)
                if missing or unexpected or skipped:
                    self._partial_load_warning = True

            # (P2-5) Return optimizer state dict if available (caller is responsible for loading)
            self._loaded_optimizer_state = checkpoint.get('optimizer_state_dict', None)

            return True

        except Exception as e:
            print(f"加载checkpoint失败: {e}")
            return False

    def save_checkpoint(self, checkpoint_path: str, optimizer=None):
        """
        保存checkpoint

        Args:
            checkpoint_path: 保存路径
            optimizer: 优化器实例（可选，用于保存优化器状态）
        """
        checkpoint = {
            'backbone': self.backbone.state_dict(),
            'cross_attention': self.cross_attention.state_dict(),
            'actor_weight_head': self.actor_weight_head.state_dict(),
            'critic_value_head': self.critic_value_head.state_dict(),
            'cash_logit': self.cash_logit.state_dict(),
            'policy_state_dict': self.state_dict(),
        }
        if self.return_prediction_head is not None:
            checkpoint['return_prediction_head'] = self.return_prediction_head.state_dict()
        # (P2-5) Save optimizer state if provided
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        torch.save(checkpoint, checkpoint_path)

    def load_pretrained_backbone(self, checkpoint_path: str) -> None:
        """
        从单股票RL训练的checkpoint加载backbone权重。

        单股票checkpoint结构：
          actor_state_dict.actor_backbone.* (56 keys)
          critic_state_dict.critic_backbone.* (56 keys)

        Args:
            checkpoint_path: 单股票RL checkpoint路径
        """
        import torch as _torch
        checkpoint = _torch.load(checkpoint_path, map_location='cpu', weights_only=False)

        # 提取 actor backbone 权重
        backbone_state_dict = None
        if isinstance(checkpoint, dict):
            # 单股票RL格式
            if 'actor_state_dict' in checkpoint:
                actor_sd = checkpoint['actor_state_dict']
                if 'actor_backbone' in actor_sd:
                    backbone_state_dict = actor_sd['actor_backbone']
            elif 'policy_state_dict' in checkpoint:
                policy_sd = checkpoint['policy_state_dict']
                if 'backbone' in policy_sd:
                    backbone_state_dict = policy_sd['backbone']

        if backbone_state_dict is None:
            raise ValueError(f"Cannot find backbone weights in {checkpoint_path}")

        # 加载到 self.backbone
        missing, unexpected = self.backbone.load_state_dict(backbone_state_dict, strict=False)
        if missing:
            print(f"[PortfolioActorCritic] Warning: missing keys when loading backbone: {missing}")
        if unexpected:
            print(f"[PortfolioActorCritic] Warning: unexpected keys in checkpoint: {unexpected}")

        print(f"[PortfolioActorCritic] Loaded backbone from {checkpoint_path} ({len(backbone_state_dict)} keys)")

    def freeze_backbone(self) -> None:
        """冻结单股 backbone 参数，保留组合层继续学习。"""
        for param in self.backbone.parameters():
            param.requires_grad = False
        total_frozen = sum(p.numel() for p in self.backbone.parameters())
        print(f"[PortfolioActorCritic] Backbone frozen ({total_frozen} params)")

    def unfreeze_backbone(self) -> None:
        """解冻单股 backbone 参数。"""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print(f"[PortfolioActorCritic] Backbone unfrozen")

    def get_trainable_params(self) -> Dict[str, int]:
        """Return trainable parameter counts grouped by module."""
        groups = {
            "backbone": self.backbone,
            "cross_attention": self.cross_attention,
            "actor": self.actor_weight_head,
            "critic": self.critic_value_head,
            "cash": self.cash_logit,
        }
        if self.return_prediction_head is not None:
            groups["return_prediction"] = self.return_prediction_head

        counts = {
            name: sum(p.numel() for p in module.parameters() if p.requires_grad)
            for name, module in groups.items()
        }
        counts["total"] = sum(counts.values())
        return counts

    @classmethod
    def load_from_checkpoint(cls, checkpoint_path: str, strict: bool = False) -> 'PortfolioActorCritic':
        """
        从checkpoint加载模型

        Args:
            checkpoint_path: checkpoint路径
            strict: 是否严格加载

        Returns:
            PortfolioActorCritic: 加载的模型
        """
        model = cls(
            state_dim=64,
            max_stocks=10,
            hidden_dim=256,
            n_attention_heads=4,
            n_attention_layers=2,
            dropout=0.2
        )
        if model.load_checkpoint(checkpoint_path, strict=strict):
            return model
        raise RuntimeError(f"无法从 {checkpoint_path} 加载模型")
