import os
import sys
import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from models.itransformer import iTransformerBackbone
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
        self.critic_value_head = ReturnPredictionHead(hidden_dim, return_pred_horizons)
        self.cash_logit = nn.Linear(hidden_dim, 1)

    def forward(self, states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            states: [batch, seq_len, features] 或 [batch, stocks, seq_len, features]

        Returns:
            actor_logits: 策略分布 [batch, num_stocks] (per-stock logits)
            critic_values: 价值估计 [batch, 1]
            cash_logits: 现金权重 [batch, 1]
            action_std: 固定的标准差 [batch, 1] (占位符，保持接口兼容)
        """
        if states.dim() == 4:
            # Portfolio 模式: [B, N, T, F] → flatten 给 backbone，再跨股票聚合
            B, N, T, F = states.shape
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

            # Critic head — use mean-pooled representation for global value estimate
            x_pooled = x.mean(dim=1)  # [B, hidden_dim]
            critic_raw = self.critic_value_head(x_pooled)  # [batch, n_horizons]
            critic_values = critic_raw.mean(dim=-1, keepdim=True)  # [batch, 1]

            # Cash logit — use mean-pooled representation for cash allocation
            cash_logits = self.cash_logit(x_pooled)  # [batch, 1]

        elif states.dim() == 3:
            # 单股票模式: [B, T, F]
            backbone_out = self.backbone(states)  # [B, hidden_dim]
            x = backbone_out.unsqueeze(1)  # [B, 1, hidden_dim]
            for layer in self.cross_attention:
                x = layer(x)
            x = x.squeeze(1)  # [B, hidden_dim]

            # Actor head: single stock, output (B, 1)
            actor_logits = self.actor_weight_head(x)  # (B, 1)

            # Critic head — always output (batch, 1)
            critic_raw = self.critic_value_head(x)  # [batch, n_horizons]
            critic_values = critic_raw.mean(dim=-1, keepdim=True)  # [batch, 1]

            # Cash logit
            cash_logits = self.cash_logit(x)  # [batch, 1]
        else:
            raise ValueError(f"Unexpected states dim: {states.dim()}, shape: {states.shape}")

        # 固定标准差（占位符，用于PPO接口兼容）
        action_std = torch.ones(cash_logits.shape[0], 1, device=cash_logits.device)

        return actor_logits, critic_values, cash_logits, action_std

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

            # 加载backbone
            backbone_keys = [k for k in checkpoint.keys() if k.startswith('backbone.')]
            if backbone_keys:
                backbone_dict = {k[len('backbone.'):]: v for k, v in checkpoint.items() if k.startswith('backbone.')}
                self.backbone.load_state_dict(backbone_dict, strict=strict)

            # 加载cross_attention
            cross_attention_keys = [k for k in checkpoint.keys() if k.startswith('cross_attention.')]
            if cross_attention_keys:
                cross_attention_dict = {k[len('cross_attention.'):]: v for k, v in checkpoint.items() if k.startswith('cross_attention.')}
                # 假设cross_attention是一个ModuleList
                for i, layer in enumerate(self.cross_attention):
                    layer_keys = [k for k in cross_attention_dict.keys() if k.startswith(f'layers.{i}.')]
                    if layer_keys:
                        layer_dict = {k[len(f'layers.{i}.'):]: v for k, v in cross_attention_dict.items() if k.startswith(f'layers.{i}.')}
                        layer.load_state_dict(layer_dict, strict=strict)

            # 加载actor_weight_head
            actor_keys = [k for k in checkpoint.keys() if k.startswith('actor_weight_head.')]
            if actor_keys:
                actor_dict = {k[len('actor_weight_head.'):]: v for k, v in checkpoint.items() if k.startswith('actor_weight_head.')}
                self.actor_weight_head.load_state_dict(actor_dict, strict=strict)

            # 加载critic_value_head
            critic_keys = [k for k in checkpoint.keys() if k.startswith('critic_value_head.')]
            if critic_keys:
                critic_dict = {k[len('critic_value_head.'):]: v for k, v in checkpoint.items() if k.startswith('critic_value_head.')}
                self.critic_value_head.load_state_dict(critic_dict, strict=strict)

            # 加载cash_logit
            cash_keys = [k for k in checkpoint.keys() if k.startswith('cash_logit.')]
            if cash_keys:
                cash_dict = {k[len('cash_logit.'):]: v for k, v in checkpoint.items() if k.startswith('cash_logit.')}
                self.cash_logit.load_state_dict(cash_dict, strict=strict)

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
            'cash_logit': self.cash_logit.state_dict()
        }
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
        """冻结backbone和cross_attention参数（课程学习Phase A）"""
        for param in self.backbone.parameters():
            param.requires_grad = False
        # (P2-6) Also freeze cross_attention in Phase A
        for param in self.cross_attention.parameters():
            param.requires_grad = False
        total_frozen = (
            sum(p.numel() for p in self.backbone.parameters()) +
            sum(p.numel() for p in self.cross_attention.parameters())
        )
        print(f"[PortfolioActorCritic] Backbone + CrossAttention frozen ({total_frozen} params)")

    def unfreeze_backbone(self) -> None:
        """解冻backbone和cross_attention参数（课程学习Phase B）"""
        for param in self.backbone.parameters():
            param.requires_grad = True
        # (P2-6) Also unfreeze cross_attention in Phase B
        for param in self.cross_attention.parameters():
            param.requires_grad = True
        print(f"[PortfolioActorCritic] Backbone + CrossAttention unfrozen")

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
