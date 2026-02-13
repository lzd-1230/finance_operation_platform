"""
Unit tests for models.losses.ReturnPredictionLoss.
"""

import pytest
import sys
import os

# 添加项目根目录到 sys.path
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

import torch
from models.losses import ReturnPredictionLoss, ReturnPredictionFocalLoss


class TestReturnPredictionLoss:
    """Tests for ReturnPredictionLoss class."""

    def test_init_basic(self):
        """Test basic initialization."""
        loss_fn = ReturnPredictionLoss()

        assert loss_fn.horizons == (1, 5, 10)
        assert loss_fn.num_horizons == 3
        assert torch.allclose(
            loss_fn.horizon_weights, torch.tensor([0.5, 0.3, 0.2]) / 1.0
        )

    def test_init_custom_horizons(self):
        """Test initialization with custom horizons."""
        horizons = (3, 7, 14, 30)
        weights = (0.4, 0.3, 0.2, 0.1)
        loss_fn = ReturnPredictionLoss(horizons=horizons, horizon_weights=weights)

        assert loss_fn.horizons == horizons
        assert loss_fn.num_horizons == 4

    def test_init_weight_normalization(self):
        """Test weight normalization."""
        weights = (2.0, 4.0, 6.0)
        loss_fn = ReturnPredictionLoss(horizon_weights=weights)

        # 权重应该被归一化
        total = 2.0 + 4.0 + 6.0
        assert torch.allclose(loss_fn.horizon_weights, torch.tensor(weights) / total)

    def test_forward_basic(self):
        """Test basic forward pass."""
        loss_fn = ReturnPredictionLoss()
        batch_size = 4
        horizons = 3

        predictions = torch.randn(batch_size, horizons)
        targets = torch.randint(0, 2, (batch_size, horizons)).float()
        masks = torch.ones(batch_size, horizons)

        loss = loss_fn(predictions, targets, masks)

        assert isinstance(loss, torch.Tensor)
        assert loss.item() > 0
        assert loss.shape == ()

    def test_forward_with_masks(self):
        """Test forward with partial masks."""
        loss_fn = ReturnPredictionLoss()
        batch_size = 4
        horizons = 3

        predictions = torch.randn(batch_size, horizons)
        targets = torch.randint(0, 2, (batch_size, horizons)).float()
        # Mask部分位置
        masks = torch.tensor(
            [
                [1.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
            ]
        )

        loss = loss_fn(predictions, targets, masks)

        assert loss.item() > 0

    def test_forward_all_masked(self):
        """Test forward with all positions masked."""
        loss_fn = ReturnPredictionLoss()
        batch_size = 4
        horizons = 3

        predictions = torch.randn(batch_size, horizons)
        targets = torch.randint(0, 2, (batch_size, horizons)).float()
        masks = torch.zeros(batch_size, horizons)

        loss = loss_fn(predictions, targets, masks)

        # 全部mask时，除零保护会返回接近0的损失
        assert loss.item() < 1e-5

    def test_forward_batch_dim(self):
        """Test forward with batch dimension."""
        loss_fn = ReturnPredictionLoss()
        batch_size = 4
        num_stocks = 2
        horizons = 3

        predictions = torch.randn(batch_size, num_stocks, horizons)
        targets = torch.randint(0, 2, (batch_size, num_stocks, horizons)).float()
        masks = torch.ones(batch_size, num_stocks, horizons)

        loss = loss_fn(predictions, targets, masks)

        assert isinstance(loss, torch.Tensor)
        assert loss.item() > 0

    def test_device_compatibility(self):
        """Test device compatibility."""
        loss_fn = ReturnPredictionLoss()

        predictions = torch.randn(4, 3)
        targets = torch.randint(0, 2, (4, 3)).float()
        masks = torch.ones(4, 3)

        # CPU
        loss_cpu = loss_fn(predictions, targets, masks)
        assert loss_cpu.device == predictions.device

        # GPU (if available)
        if torch.cuda.is_available():
            predictions_gpu = predictions.cuda()
            targets_gpu = targets.cuda()
            masks_gpu = masks.cuda()
            loss_gpu = loss_fn(predictions_gpu, targets_gpu, masks_gpu)
            assert loss_gpu.device == predictions_gpu.device


class TestReturnPredictionFocalLoss:
    """Tests for ReturnPredictionFocalLoss class."""

    def test_init_basic(self):
        """Test basic Focal loss initialization."""
        loss_fn = ReturnPredictionFocalLoss()

        assert loss_fn.horizons == (1, 5, 10)
        assert loss_fn.alpha == 0.25
        assert loss_fn.gamma == 2.0

    def test_init_custom_focal_params(self):
        """Test Focal loss with custom parameters."""
        loss_fn = ReturnPredictionFocalLoss(alpha=0.5, gamma=3.0)

        assert loss_fn.alpha == 0.5
        assert loss_fn.gamma == 3.0

    def test_forward_focal_loss(self):
        """Test Focal loss forward pass."""
        loss_fn = ReturnPredictionFocalLoss()
        batch_size = 4
        horizons = 3

        predictions = torch.randn(batch_size, horizons)
        targets = torch.randint(0, 2, (batch_size, horizons)).float()
        masks = torch.ones(batch_size, horizons)

        loss = loss_fn(predictions, targets, masks)

        assert isinstance(loss, torch.Tensor)
        assert loss.item() > 0

    def test_focal_vs_standard_loss(self):
        """Test that focal loss differs from standard BCE."""
        focal_loss_fn = ReturnPredictionFocalLoss()
        standard_loss_fn = ReturnPredictionLoss()

        predictions = torch.randn(4, 3)
        targets = torch.randint(0, 2, (4, 3)).float()
        masks = torch.ones(4, 3)

        focal_loss = focal_loss_fn(predictions, targets, masks)
        standard_loss = standard_loss_fn(predictions, targets, masks)

        # Focal loss应该比标准BCE损失小
        assert focal_loss.item() < standard_loss.item()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
