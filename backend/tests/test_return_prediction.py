"""
单元测试：收益率分类预测辅助任务

验证内容:
1. ReturnPredictionHead 输出维度正确
2. ReturnPredictionLoss 损失计算正确
3. 动态权重调度函数正确
"""

import sys
import os
import torch
import numpy as np
import unittest

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestReturnPredictionHead(unittest.TestCase):
    """测试 ReturnPredictionHead 模块"""

    def setUp(self):
        from models.aux_heads import ReturnPredictionHead
        self.hidden_dim = 256
        self.horizons = (1, 5, 10)
        self.head = ReturnPredictionHead(
            hidden_dim=self.hidden_dim,
            horizons=self.horizons,
            dropout=0.1
        )

    def test_single_stock_output_shape(self):
        """测试单股票输入的输出维度"""
        batch_size = 4
        features = torch.randn(batch_size, self.hidden_dim)
        output = self.head(features)
        self.assertEqual(output.shape, (batch_size, len(self.horizons)))

    def test_multi_stock_output_shape(self):
        """测试多股票输入的输出维度"""
        batch_size = 4
        num_stocks = 5
        features = torch.randn(batch_size, num_stocks, self.hidden_dim)
        output = self.head(features)
        self.assertEqual(output.shape, (batch_size, num_stocks, len(self.horizons)))

    def test_horizon_scaling(self):
        """分类头不再使用horizon缩放"""
        self.assertFalse(hasattr(self.head, 'horizon_scales'))


class TestReturnPredictionLoss(unittest.TestCase):
    """测试 ReturnPredictionLoss 模块"""

    def setUp(self):
        from models.losses import ReturnPredictionLoss
        self.horizons = (1, 5, 10)
        self.horizon_weights = (0.5, 0.3, 0.2)
        self.loss_fn = ReturnPredictionLoss(
            horizons=self.horizons,
            horizon_weights=self.horizon_weights
        )

    def test_loss_calculation(self):
        """测试损失计算"""
        batch_size = 4
        num_horizons = len(self.horizons)
        predictions = torch.randn(batch_size, num_horizons)  # logits
        targets = torch.randint(0, 2, (batch_size, num_horizons)).float()
        masks = torch.ones(batch_size, num_horizons)
        loss = self.loss_fn(predictions, targets, masks)
        self.assertTrue(loss.item() >= 0)
        self.assertEqual(loss.dim(), 0)

    def test_mask_handling(self):
        """测试mask处理"""
        batch_size = 4
        num_horizons = len(self.horizons)
        predictions = torch.zeros(batch_size, num_horizons)
        targets = torch.ones(batch_size, num_horizons)
        masks_zero = torch.zeros(batch_size, num_horizons)
        loss_zero = self.loss_fn(predictions, targets, masks_zero)
        self.assertLess(loss_zero.item(), 0.01)

    def test_weight_schedule(self):
        """测试动态权重调度"""
        from models.losses import ReturnPredictionLoss
        total_steps = 1000
        weight_0 = ReturnPredictionLoss.get_weight_schedule(0, total_steps)
        weight_500 = ReturnPredictionLoss.get_weight_schedule(500, total_steps)
        weight_1000 = ReturnPredictionLoss.get_weight_schedule(1000, total_steps)
        self.assertGreater(weight_0, weight_500)
        self.assertGreater(weight_500, weight_1000)


class TestReturnPredictionConfig(unittest.TestCase):
    """测试 ReturnPredictionConfig 配置"""

    def test_config_defaults(self):
        """测试配置默认值"""
        from core.config import ReturnPredictionConfig
        config = ReturnPredictionConfig()
        self.assertFalse(config.enabled)
        self.assertEqual(config.horizons, (1, 5, 10))
        self.assertEqual(config.horizon_weights, (0.5, 0.3, 0.2))
        self.assertEqual(config.threshold_return, 0.05)

    def test_config_in_system_config(self):
        """测试配置集成到 SystemConfig"""
        from core.config import SystemConfig
        config = SystemConfig()
        self.assertTrue(hasattr(config, 'return_prediction'))


class TestTrainingSessionMode(unittest.TestCase):
    """测试训练session的mode字段"""

    def test_session_mode_field(self):
        """测试TrainingSession包含mode字段"""
        from training.trainer import TrainingSession
        session = TrainingSession(id="test_session")
        self.assertEqual(session.mode, "single")

    def test_session_to_dict_includes_mode(self):
        """测试to_dict包含mode字段"""
        from training.trainer import TrainingSession
        session = TrainingSession(id="test_session", mode="portfolio")
        session_dict = session.to_dict()
        self.assertIn('mode', session_dict)
        self.assertEqual(session_dict['mode'], "portfolio")


class TestRolloutBufferReturnTargets(unittest.TestCase):
    """测试 RolloutBuffer 的收益率标签存储"""

    def test_store_return_targets(self):
        """测试存储收益率标签"""
        from agents.buffer import RolloutBuffer
        buffer = RolloutBuffer(store_return_targets=True)
        state = torch.randn(1, 10, 20)
        action = torch.tensor([0.5])
        logprob = torch.tensor([-0.5])
        reward = 1.0
        state_value = torch.tensor([10.0])
        is_terminal = False
        return_targets = np.array([0.0, 1.0, 0.0])
        return_masks = np.array([1.0, 1.0, 0.0])
        buffer.add(state, action, logprob, reward, state_value, is_terminal,
                   return_targets=return_targets, return_masks=return_masks)
        self.assertEqual(len(buffer.return_targets), 1)
        self.assertEqual(len(buffer.return_masks), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
