"""
Loss functions for auxiliary tasks.

This module contains loss functions used for auxiliary prediction tasks
in multi-task reinforcement learning.
"""

import torch
import torch.nn as nn
from typing import Tuple


class ReturnPredictionLoss(nn.Module):
    """
    可复用的收益率分类预测损失

    支持:
    - Mask处理 (边界情况，如episode末尾无法计算未来收益)
    - Horizon加权 (近期预测更重要)
    - 动态权重调度 (训练初期高权重，后期低权重)

    Loss = Σ_h w_h * BCEWithLogits(pred_h, target_h) * mask_h
    """

    def __init__(
        self,
        horizons: Tuple[int, ...] = (20, -20),
        horizon_weights: Tuple[float, ...] = (1.0, 1.0)
    ):
        """
        初始化收益率预测损失

        Args:
            horizons: 预测周期元组
            horizon_weights: 每个horizon的权重，会被归一化
        """
        super().__init__()
        self.horizons = horizons
        self.num_horizons = len(horizons)

        # 归一化权重
        weights = torch.tensor(horizon_weights, dtype=torch.float32)
        weights = weights / weights.sum()
        self.register_buffer('horizon_weights', weights)
        self.bce = nn.BCEWithLogitsLoss(reduction='none')

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        masks: torch.Tensor
    ) -> torch.Tensor:
        """
        计算加权BCEWithLogits损失

        Args:
            predictions: 预测logits (B, H) 或 (B, N, H)
            targets: 目标标签，与predictions形状相同
            masks: 有效性掩码，1表示有效，0表示无效

        Returns:
            标量损失值
        """
        # 计算BCE损失 (logits)
        bce_errors = self.bce(predictions, targets)

        # 应用mask
        masked_errors = bce_errors * masks

        # 应用horizon权重
        # horizon_weights shape: (H,)
        # 需要广播到 (B, H) 或 (B, N, H)
        # 确保 horizon_weights 与输入张量在同一设备上
        weights = self.horizon_weights.to(masked_errors.device)
        weighted_errors = masked_errors * weights

        # 计算平均损失（只考虑有效样本）
        total_loss = weighted_errors.sum()
        num_valid = masks.sum() + 1e-8  # 避免除零

        return total_loss / num_valid

    @staticmethod
    def get_weight_schedule(
        step: int,
        total_steps: int,
        initial_weight: float = 0.5,
        final_weight: float = 0.01,
        warmup_ratio: float = 0.2,
        decay_start_ratio: float = 0.8
    ) -> float:
        """
        动态权重调度: 前期高权重（辅助学习表征），后期低权重（专注RL目标）

        调度策略:
        - [0, 20%]: 线性从 initial_weight 降到中间值
        - [20%, 80%]: 保持中间值
        - [80%, 100%]: 线性从中间值降到 final_weight

        Args:
            step: 当前训练步数
            total_steps: 总训练步数
            initial_weight: 初始权重
            final_weight: 最终权重
            warmup_ratio: warmup阶段比例
            decay_start_ratio: 开始衰减的比例

        Returns:
            当前步的辅助任务损失权重
        """
        if total_steps <= 0:
            return initial_weight

        progress = step / total_steps
        middle_weight = (initial_weight + final_weight) / 2

        if progress < warmup_ratio:
            # Warmup阶段：从高权重线性下降
            t = progress / warmup_ratio
            return initial_weight - (initial_weight - middle_weight) * t
        elif progress < decay_start_ratio:
            # 中间阶段：保持中间权重
            return middle_weight
        else:
            # 衰减阶段：线性下降到最终权重
            t = (progress - decay_start_ratio) / (1.0 - decay_start_ratio)
            return middle_weight - (middle_weight - final_weight) * t


class ReturnPredictionFocalLoss(nn.Module):
    """
    Focal Loss for return prediction classification with mask/horizon support.

    Supports class imbalance in two modes:
    - fixed alpha
    - auto alpha (estimated from valid-label positive rate with EMA smoothing)
    """

    def __init__(
        self,
        horizons: Tuple[int, ...] = (20, -20),
        horizon_weights: Tuple[float, ...] = (1.0, 1.0),
        gamma: float = 2.0,
        alpha_mode: str = "auto",
        alpha: float = 0.25,
        ema_momentum: float = 0.95
    ):
        super().__init__()
        self.horizons = horizons
        self.num_horizons = len(horizons)
        self.gamma = float(gamma)
        self.alpha_mode = str(alpha_mode).lower()
        self.alpha = float(alpha)
        self.ema_momentum = float(ema_momentum)

        weights = torch.tensor(horizon_weights, dtype=torch.float32)
        weights = weights / weights.sum()
        self.register_buffer("horizon_weights", weights)
        # Track per-horizon positive rate for stable auto alpha.
        self.register_buffer("running_pos_rate", torch.full((self.num_horizons,), 0.5))
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def _get_auto_alpha_factors(self, targets: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        """
        Build per-element alpha factors with per-horizon EMA positive-rate estimation.
        """
        device = targets.device
        running_pos_rate = self.running_pos_rate.to(device)

        # Reduce all dimensions except horizon dim.
        reduce_dims = tuple(range(targets.dim() - 1))
        valid = masks.sum(dim=reduce_dims)  # [H]
        pos = (targets * masks).sum(dim=reduce_dims)  # [H]
        batch_pos_rate = pos / (valid + 1e-8)
        batch_pos_rate = torch.clamp(batch_pos_rate, 1e-4, 1.0 - 1e-4)

        # Update EMA only when current batch has valid samples.
        valid_h = valid > 0
        updated_rate = running_pos_rate.clone()
        updated_rate[valid_h] = (
            self.ema_momentum * running_pos_rate[valid_h]
            + (1.0 - self.ema_momentum) * batch_pos_rate[valid_h]
        )
        self.running_pos_rate.copy_(updated_rate.detach().to(self.running_pos_rate.device))

        # Positive class gets larger alpha when it is rare.
        alpha_pos = torch.clamp(1.0 - updated_rate, 0.05, 0.95)  # [H]
        alpha_neg = 1.0 - alpha_pos
        return alpha_pos * targets + alpha_neg * (1.0 - targets)

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        masks: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute weighted focal loss with masks.
        """
        probs = torch.sigmoid(predictions)
        bce_errors = self.bce(predictions, targets)

        # p_t = p if y=1 else (1-p)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        pt = torch.clamp(pt, 1e-6, 1.0 - 1e-6)

        if self.alpha_mode == "fixed":
            alpha = torch.clamp(torch.tensor(self.alpha, device=targets.device), 1e-4, 1.0 - 1e-4)
            alpha_factor = alpha * targets + (1.0 - alpha) * (1.0 - targets)
        else:
            alpha_factor = self._get_auto_alpha_factors(targets, masks)

        focal_factor = torch.pow(1.0 - pt, self.gamma)
        focal_errors = alpha_factor * focal_factor * bce_errors

        masked_errors = focal_errors * masks
        weights = self.horizon_weights.to(masked_errors.device)
        weighted_errors = masked_errors * weights

        total_loss = weighted_errors.sum()
        num_valid = masks.sum() + 1e-8
        return total_loss / num_valid


class ReturnPredictionTriClassLoss(nn.Module):
    """
    Cross-entropy loss for mutually-exclusive return event classes.

    Target order is:
    - 0: down event
    - 1: neutral / no large event
    - 2: up event

    Targets are passed as one-hot vectors to keep buffer/detail semantics
    compatible with other return prediction modes.
    """

    def __init__(
        self,
        class_weights: Tuple[float, float, float] = (3.0, 1.0, 3.0),
        class_weight_mode: str = "balanced",
        focal_gamma: float = 0.0,
        max_class_weight: float = 8.0,
        neutral_false_positive_weight: float = 0.0,
    ):
        super().__init__()
        weights = torch.tensor(class_weights, dtype=torch.float32)
        weights = weights / torch.clamp(weights.mean(), min=1e-8)
        self.register_buffer("class_weights", weights)
        self.class_weight_mode = str(class_weight_mode).lower()
        self.focal_gamma = max(0.0, float(focal_gamma))
        self.max_class_weight = max(1.0, float(max_class_weight))
        self.neutral_false_positive_weight = max(0.0, float(neutral_false_positive_weight))

    def _weights_for_batch(self, class_indices: torch.Tensor, device: torch.device) -> torch.Tensor:
        if self.class_weight_mode not in {"balanced", "auto"}:
            return self.class_weights.to(device)

        counts = torch.bincount(class_indices, minlength=3).float().to(device)
        present = counts > 0
        total = counts.sum()
        weights = torch.ones(3, device=device)
        if total <= 0:
            return weights

        # Inverse-frequency weights only for classes present in the current
        # update batch. Missing classes stay neutral to avoid exploding a batch
        # that has no supervisory signal for that class.
        weights[present] = total / (counts[present] * float(present.sum().item()))
        weights = torch.clamp(weights, min=0.1, max=self.max_class_weight)
        weights = weights / torch.clamp(weights[present].mean(), min=1e-8)
        return weights

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        masks: torch.Tensor
    ) -> torch.Tensor:
        if predictions.shape[-1] != 3:
            raise ValueError(
                f"event_triclass expects 3 logits (down/neutral/up), got {predictions.shape[-1]}"
            )

        pred_flat = predictions.reshape(-1, 3)
        target_flat = targets.reshape(-1, 3)
        mask_flat = masks.reshape(-1, 3)
        valid = mask_flat.sum(dim=-1) > 0
        if not torch.any(valid):
            return pred_flat.sum() * 0.0

        class_indices = torch.argmax(target_flat[valid], dim=-1).long()
        valid_logits = pred_flat[valid]
        weights = self._weights_for_batch(class_indices, predictions.device)
        ce = nn.functional.cross_entropy(
            valid_logits,
            class_indices,
            weight=weights,
            reduction="none",
        )
        if self.focal_gamma > 0.0:
            probs = torch.softmax(valid_logits, dim=-1)
            pt = probs.gather(1, class_indices.unsqueeze(1)).squeeze(1)
            pt = torch.clamp(pt, 1e-6, 1.0 - 1e-6)
            ce = torch.pow(1.0 - pt, self.focal_gamma) * ce
        loss = ce.mean()

        if self.neutral_false_positive_weight > 0.0:
            neutral = class_indices == 1
            if torch.any(neutral):
                probs = torch.softmax(valid_logits[neutral], dim=-1)
                false_alert_prob = probs[:, 0] + probs[:, 2]
                loss = loss + self.neutral_false_positive_weight * false_alert_prob.mean()
        return loss


class ReturnPredictionValueLoss(nn.Module):
    """
    SmoothL1 loss for scalar return direction value in [-1, 1].

    The prediction target follows AlphaGo-Zero-style value semantics:
    -1 means future return is bearish, 0 neutral, +1 bullish.
    """

    def __init__(self, beta: float = 1.0):
        super().__init__()
        self.beta = float(beta)

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        masks: torch.Tensor
    ) -> torch.Tensor:
        if predictions.dim() == 1:
            predictions = predictions.unsqueeze(-1)
        if targets.dim() == 1:
            targets = targets.unsqueeze(-1)
        if masks.dim() == 1:
            masks = masks.unsqueeze(-1)

        errors = nn.functional.smooth_l1_loss(
            predictions,
            targets,
            reduction="none",
            beta=self.beta,
        )
        masked_errors = errors * masks
        valid = masks.sum()
        if valid <= 0:
            return masked_errors.sum() * 0.0
        return masked_errors.sum() / valid


if __name__ == "__main__":
    # 测试 ReturnPredictionLoss
    batch_size = 4
    num_horizons = 3

    loss_fn = ReturnPredictionLoss(
        horizons=(1, 5, 10),
        horizon_weights=(0.5, 0.3, 0.2)
    )

    # 模拟预测logits和目标标签
    predictions = torch.randn(batch_size, num_horizons)
    targets = torch.randint(0, 2, (batch_size, num_horizons)).float()

    # 模拟mask（最后一个样本的10天horizon无效）
    masks = torch.ones(batch_size, num_horizons)
    masks[-1, -1] = 0.0  # 最后一个样本的10天预测无效

    loss = loss_fn(predictions, targets, masks)
    print(f"Loss: {loss.item():.4f}")

    # 测试权重调度
    total_steps = 1000
    for step in [0, 100, 200, 500, 800, 900, 1000]:
        weight = ReturnPredictionLoss.get_weight_schedule(step, total_steps)
        print(f"Step {step}: weight = {weight:.4f}")

    print("ReturnPredictionLoss tests passed!")
