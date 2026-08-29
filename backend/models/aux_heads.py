"""
Auxiliary prediction heads for multi-task learning.

This module contains auxiliary prediction heads that can be attached to
backbone networks for multi-task learning. These heads enable the model
to learn additional supervised signals alongside the main RL objective.
"""

import torch
import torch.nn as nn
from typing import Tuple


class ReturnPredictionHead(nn.Module):
    """
    可复用的收益率预测头

    设计要点:
    - 独立模块，可挂载到任意backbone
    - 支持多horizon预测
    - 支持单股票和多股票输入

    单股票: (B, hidden_dim) -> (B, num_horizons)
    多股票: (B, N, hidden_dim) -> (B, N, num_horizons)

    预测目标:
    - direction_value: tanh 标量，-1=偏跌，0=中性，+1=偏涨
    - large_trend_binary: 单 logit，sigmoid 后表示中期大上涨概率
    - threshold_binary: 未来收益率是否超过阈值的分类 logits
    - event_triclass/pivot_event_triclass: 互斥事件分类 logits，顺序为 down / neutral / up
    """

    def __init__(
        self,
        hidden_dim: int,
        horizons: Tuple[int, ...] = (1, 5, 10),
        dropout: float = 0.1,
        target_mode: str = "direction_value",
    ):
        """
        初始化收益率预测头

        Args:
            hidden_dim: 输入特征维度（来自backbone）
            horizons: 预测周期元组，如 (1, 5, 10) 天
            dropout: Dropout比率
            target_mode: direction_value、large_trend_binary、threshold_binary 或三分类事件模式
        """
        super().__init__()
        self.horizons = horizons
        self.target_mode = str(target_mode or "threshold_binary").lower()
        if self.target_mode in {"direction_value", "large_trend_binary"}:
            self.num_horizons = 1
        elif self.target_mode in {"event_triclass", "threshold_triclass", "pivot_event_triclass"}:
            self.num_horizons = 3
        else:
            self.num_horizons = len(horizons)
        # 预测网络：MLP with hidden layer
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, self.num_horizons)
        )

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        """初始化网络权重"""
        for module in self.predictor.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        前向传播，支持单股票和多股票输入

        Args:
            features: 来自backbone的特征
                - 单股票: (B, hidden_dim)
                - 多股票: (B, N, hidden_dim)

        Returns:
            predictions: 预测值
                - 单股票: (B, num_horizons)
                - 多股票: (B, N, num_horizons)
        """
        output = self.predictor(features)
        if self.target_mode == "direction_value":
            return torch.tanh(output)
        return output

    def get_horizon_indices(self) -> Tuple[int, ...]:
        """返回预测的horizon列表"""
        return self.horizons


class MultiTaskHead(nn.Module):
    """
    多任务预测头容器

    可以同时管理多个辅助任务头，如：
    - 收益率预测
    - 波动率预测
    - 方向预测（分类）

    Phase 2 扩展用
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.heads = nn.ModuleDict()

    def add_head(self, name: str, head: nn.Module) -> None:
        """添加一个预测头"""
        self.heads[name] = head

    def forward(self, features: torch.Tensor) -> dict:
        """
        前向传播所有头

        Args:
            features: 来自backbone的特征

        Returns:
            Dict[str, Tensor]: 每个头的预测结果
        """
        outputs = {}
        for name, head in self.heads.items():
            outputs[name] = head(features)
        return outputs


if __name__ == "__main__":
    # 测试 ReturnPredictionHead
    batch_size = 4
    hidden_dim = 256
    horizons = (1, 5, 10)

    head = ReturnPredictionHead(hidden_dim=hidden_dim, horizons=horizons)

    # 测试单股票输入
    single_features = torch.randn(batch_size, hidden_dim)
    single_pred = head(single_features)
    print(f"Single stock prediction shape: {single_pred.shape}")  # (4, 3)
    assert single_pred.shape == (batch_size, len(horizons))

    # 测试多股票输入
    num_stocks = 5
    multi_features = torch.randn(batch_size, num_stocks, hidden_dim)
    multi_pred = head(multi_features)
    print(f"Multi stock prediction shape: {multi_pred.shape}")  # (4, 5, 3)
    assert multi_pred.shape == (batch_size, num_stocks, len(horizons))

    print("ReturnPredictionHead tests passed!")
